"""
The models of the requests and responses of the API (their schemas are
in its contract, openapi.json).
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from gbkfit_server.services.jobs import TASKS


__all__ = [
    'ArrayInfo',
    'ArrayProblem',
    'CatalogueLine',
    'ChangeInfo',
    'ChangesRequest',
    'ChannelVelocities',
    'ChannelsInfo',
    'CheckRequest',
    'CheckResult',
    'ComponentPartInfo',
    'ComponentType',
    'CopyRequest',
    'CubeRenderInfo',
    'DataErrorsInfo',
    'DatasetGivesInfo',
    'DatasetGivesRequest',
    'DatasetMapRequest',
    'DatasetMomentsRequest',
    'DatasetPictureInfo',
    'DatasetPictureRequest',
    'DatasetRequest',
    'DeviceInfo',
    'Diagnostic',
    'FieldInfo',
    'FileEntry',
    'FitCurvesInfo',
    'FittedDatasetInfo',
    'FittedRunInfo',
    'FitterKindInfo',
    'FitterRequest',
    'FluxesInfo',
    'FolderInfo',
    'GalaxyExtraRequest',
    'GalaxyInfo',
    'GalaxyRenderRequest',
    'GalaxyRequest',
    'GalaxyValuesRequest',
    'GalaxyVolumeRequest',
    'HeaderInfo',
    'ImportRequest',
    'JobInfo',
    'JobRequest',
    'LSFRequest',
    'LSFViewInfo',
    'LensInfo',
    'LensParamInfo',
    'LensRequest',
    'LensViewInfo',
    'LensViewRequest',
    'MassScaleInfo',
    'MeritsInfo',
    'ObservationMeritsInfo',
    'ObservationRequest',
    'ObservedArrayInfo',
    'ObservedInfo',
    'ObservedRequest',
    'PSFRequest',
    'PSFViewInfo',
    'ParamInfo',
    'PartFluxInfo',
    'PartInfo',
    'PartRequest',
    'PieceContent',
    'PieceFolder',
    'PieceLink',
    'PieceReference',
    'PieceRename',
    'PieceRequest',
    'PlacementInfo',
    'PreferencesInfo',
    'PreparationInfo',
    'Problem',
    'ProfilesView',
    'ProjectInfo',
    'ProjectRename',
    'ProjectRequest',
    'ProjectRun',
    'RangeInfo',
    'RecipeFileInfo',
    'RecipeInfo',
    'RenderInfo',
    'RotationInfo',
    'RunCurvesRequest',
    'RunInfo',
    'RunningInfo',
    'SamplingInfo',
    'ServerInfo',
    'SessionInfo',
    'SessionRequest',
    'SetupCurvesRequest',
    'SetupFluxesRequest',
    'SetupInfo',
    'SetupObservedRequest',
    'SetupParamInfo',
    'SetupRequest',
    'SpectrumView',
    'WidthInfo'
]


class ServerInfo(BaseModel):
    """
    The server: its name and version, the path of its API, and the names
    of the pages it serves (at /<name>/).
    """
    name: str
    version: str
    api: str
    pages: list[str]


class WorkspaceInfo(BaseModel):
    """
    The folder that the server serves: its path (absolute) and its name,
    and whether it is itself a project ('.'), its only one.
    """
    folder: str
    name: str
    is_project: bool


class PieceReference(BaseModel):
    """A piece (or a setup) of a project: its folder and name."""
    folder: str
    name: str


class PieceLink(BaseModel):
    """
    A piece (or a setup) that names a piece (source), the piece it names
    (target), and whether that piece is missing (named, but not in the
    project: e.g. deleted).
    """
    source: PieceReference
    target: PieceReference
    missing: bool


class SetupPair(BaseModel):
    """
    An observation that a setup pairs with a dataset, all by name.
    """
    setup: str
    observation: str
    dataset: str


class PieceFolder(BaseModel):
    """
    A folder of the pieces (or the setups) of projects (see
    gbkfit.project.FOLDERS): its name (e.g. 'psfs'), and the family of
    its pieces in the schema, if they are members of one (e.g. 'psf').
    """
    name: str
    family: str | None = None


class ProjectRun(BaseModel):
    """
    A run of a setup of a project (see gbkfit.project.Project.runs): the
    name of the setup, the number of the run, and its folder (relative
    to the workspace).
    """
    setup: str
    number: int
    path: str


class ProjectInfo(BaseModel):
    """
    A project: its path, the names of its pieces and setups by folder
    (e.g. 'galaxies'), its runs (see ProjectRun), and its links: each
    piece or setup that names a piece, with the piece it names
    (see PieceLink). Also whether it has notes (its README.md), the file
    of each piece (YAML or JSON; relative to the workspace), the type
    of each piece that has one (its option 'type'), and when the file of
    each piece last changed (ISO 8601, UTC), by folder and name, the
    observations paired with a dataset in a setup (see SetupPair), and
    the status of the latest run of each setup that has run ('running',
    'complete', 'failed', 'interrupted' or 'paused'; see RunInfo), by
    name; and whether it was made with an older GBKFIT: nothing is
    written in it before it is migrated.
    """
    path: str
    pieces: dict[str, list[str]]
    runs: list[ProjectRun]
    links: list[PieceLink]
    notes: bool = False
    files: dict[str, dict[str, str]] = {}
    types: dict[str, dict[str, str]] = {}
    modified: dict[str, dict[str, str]] = {}
    pairs: list[SetupPair] = []
    latest: dict[str, str] = {}
    older: bool = False


class ProjectRename(BaseModel):
    """The new folder of a project, in the workspace."""
    path: str


class CopyRequest(BaseModel):
    """A piece (or a setup) of a project to copy: its path."""
    path: str


class PieceRename(BaseModel):
    """The new name of a piece (a path in its folder, without .yaml)."""
    name: str


class GalaxyRequest(BaseModel):
    """
    A galaxy to describe: the project of its piece, and its options (its
    files relative to the project).
    """
    project: str
    galaxy: dict[str, Any]


class GalaxyValuesRequest(GalaxyRequest):
    """
    A galaxy to check at the values of its parameters (numbers, or lists
    of them for vectors; the defaults for those not given).
    """
    properties: dict[str, Any] = {}


class ComponentPartInfo(BaseModel):
    """
    A part of a type of component (see gbkfit's ComponentPart): its
    option, and the option of the height traits paired with its traits,
    if any.
    """
    option: str
    heights: str | None


class ComponentType(BaseModel):
    """
    A type of component: its role and its shape, the two halves of its
    type, with their titles (e.g. 'line', 'Lines'; 'thick_disk',
    'Thick disk'; see gbkfit's Component.role_name), its parts, in the
    order people read them (see Component.parts; its other options are
    its settings), and the traits it takes (see TraitTable), if it takes
    traits: the types of its traits of each kind
    (e.g. 'vpt': ['uniform', 'arctan', ...]), and the directions of its
    velocity and dispersion traits.
    """
    role: str
    role_title: str
    shape: str
    shape_title: str
    parts: list[ComponentPartInfo]
    traits: dict[str, list[str]]
    directions: list[str]
    dispersion_directions: list[str]


class CatalogueLine(BaseModel):
    """
    An emission line of the catalogue of GBKFIT (see its LineCatalogue):
    its name and its rest as text (e.g. '6564.61 Angstrom', in vacuum);
    and if asked (see the route /lines), its rest in the unit of a
    spectral axis, its wavelength in the medium of the axis (none of a
    rest of the other kind, or in air below 2000 Angstrom), and its
    velocity from a rest (km/s, of the convention of that rest: optical
    of a wavelength, radio of a frequency).
    """
    name: str
    rest: str
    value: float | None = None
    velocity: float | None = None


class Problem(BaseModel):
    """
    A problem of the options of a piece (see gbkfit's ConfigProblem): an
    error or a warning, the path of the option that fixes it ([] if
    none) and its message.
    """
    severity: Literal['error', 'warning']
    path: list[str | int]
    message: str


class RangeInfo(BaseModel):
    """
    The valid range of a parameter (see gbkfit's ValidRange): its ends
    (none where it has none) and whether each is out of it (exclusive).
    """
    min: float | None
    max: float | None
    min_exclusive: bool
    max_exclusive: bool


class ParamInfo(BaseModel):
    """
    A parameter of a piece (see gbkfit's ParamDesc): its name, its title
    and description, its number of elements, default, unit, valid range
    and period, and the option of the piece that makes it, as a path
    (e.g. ['components', 0, 'vptraits', 1]; see Galaxy.param_owners).
    """
    name: str
    title: str | None
    desc: str | None
    size: int
    default: float | None
    unit: str | None
    range: RangeInfo
    period: float | None
    owner: list[str | int]


class LensParamInfo(ParamInfo):
    """
    A parameter of a lens (see ParamInfo), with its name in its piece
    (key, e.g. theta_e of main_theta_e).
    """
    key: str


class SetupParamInfo(ParamInfo):
    """
    A parameter of a setup (see ParamInfo; its owner the option of the
    setup that makes it): the item it is of (item; '' for one galaxy
    without a name), the properties the layers of the setup give it, by
    key, the file of the layer that gives them (source; relative to
    the project); the solve that takes it from the data (e.g. {type:
    gauss, mean: 1, std: 0.5, min: 0}, as the solve of a property), of a
    flux scale that the fit can solve; else null; and what the relative
    step of the finite differences of least squares is a fraction of, in
    its unit, of a free one (null: not one for all its elements).
    """
    item: str
    properties: dict[str, Any]
    source: str | None
    solve: dict[str, Any] | None
    step_scale: float | None


class GalaxyInfo(BaseModel):
    """
    A galaxy as the library describes it (see Galaxies.describe): its
    parameters, in its order, its problems ({severity, path, message};
    paths in the galaxy), whether it was made as a whole (else its
    parameters are those of its parts made on their own), the length
    (kpc) of an arcsec at it, if its distance has no parameters (e.g.
    from its redshift; in the default cosmology), and the indices of its
    components that its mass moves (null if not made as a whole).
    """
    parameters: list[ParamInfo]
    problems: list[Problem]
    whole: bool
    kpc_per_arcsec: float | None
    moved_by_mass: list[int] | None


class LensRequest(BaseModel):
    """
    A lens to describe: the project of its piece, and its options (its
    files relative to the project).
    """
    project: str
    lens: dict[str, Any]


class LensInfo(BaseModel):
    """
    A lens as the library describes it (see Lenses.describe): its
    parameters, by the names of the lens (their owner, their piece:
    ['pieces', i]), and its problems.
    """
    parameters: list[LensParamInfo]
    problems: list[Problem]


class ObservationRequest(BaseModel):
    """
    An observation to describe, alone (without data): its project, and
    the observation (a piece of the project by name, or its options: the
    pieces it names, of the project; its files relative to it).
    """
    project: str
    observation: str | dict[str, Any]


class ObservationInfo(BaseModel):
    """
    An observation alone, without data: its problems, the options that
    it takes from the data of a fit ([] of one that gives its own
    sampling), and whether its model can have missing values where the
    data have some (null if it cannot be made).
    """
    problems: list[Problem]
    from_data: list[str]
    missing_values: bool | None


class DatasetGivesRequest(BaseModel):
    """
    A dataset to copy into an observation of a type
    (see Observations.of_dataset): the project, the dataset (a piece of
    the project by name, or its options), and the type of the
    observation (null for that of such data).
    """
    project: str
    dataset: str | dict[str, Any]
    type: str | None = None


class PartRequest(BaseModel):
    """
    A part that observations share to describe: the project of its
    piece, its family (a PSF, an LSF or a noise) and its options (its
    files relative to the project).
    """
    project: str
    family: Literal['psf', 'lsf', 'noise']
    part: dict[str, Any]


class WidthInfo(BaseModel):
    """
    A unit of the widths of an LSF, and its kind (see the library's
    WIDTH_KINDS; e.g. Angstrom, of wavelength).
    """
    unit: str
    kind: str | None


class PartInfo(BaseModel):
    """
    A part that observations share as the library describes it (see
    Observations.describe_part): its problems, and of an LSF with no
    error, the units of its widths, which tell what it needs to be drawn
    (e.g. Angstrom, of wavelength: a rest of a line).
    """
    problems: list[Problem]
    widths: list[WidthInfo] | None


class FitterRequest(BaseModel):
    """
    A fitter to describe: the project of its piece and its options (its
    files relative to the project).
    """
    project: str
    fitter: dict[str, Any]


class FitterKindInfo(BaseModel):
    """
    A kind of fitter of the library (see the service's FitterKind): its
    type, what it is (its family, and its title), what it gives besides
    its solutions and their uncertainty, what it needs of the objective,
    whether it evaluates points in batches, the fewest free elements it
    fits, and the properties of the free elements it reads (null: those
    of the fitter it runs).
    """
    type: str
    family: Literal[
        'least_squares', 'optimizer', 'mcmc', 'nested', 'grid',
        'multistart']
    family_title: str
    gives: list[Literal['posterior', 'evidence']]
    needs: list[Literal['residuals']]
    batches: bool
    min_free: int
    properties: list[str] | None


class SetupRequest(BaseModel):
    """
    A setup to describe: its path (of a project, relative to the
    workspace) and its options (e.g. as it is edited, not saved yet).
    """
    path: str
    setup: dict[str, Any]


class FieldInfo(BaseModel):
    """
    The field of an observation on the sky (see Field): its centre (x,
    y; arcsec, as the model measures positions, from its reference
    pixel, which can be off the image), its width and height (arcsec),
    the rotation of its pixels (degrees), and its pixels: how many
    across and up, and their size (arcsec).
    """
    centre: tuple[float, float]
    size: tuple[float, float]
    rota: float
    pixels: tuple[int, int]
    step: tuple[float, float]


class SlitInfo(BaseModel):
    """
    The slit of an observation on the sky (see Slit): its centre (x, y;
    arcsec), its length and width (arcsec), and its position angle, the
    way the positions along it increase (degrees).
    """
    centre: tuple[float, float]
    length: float
    width: float
    angle: float


class RegionMapInfo(BaseModel):
    """
    The regions of an observation of data in regions over its field: a
    map of it (its pixels across and up), and the region of each pixel
    (x fastest; 0-based, -1: in none; the smallest of those that
    overlap).
    """
    pixels: tuple[int, int]
    region: list[int]


class ChannelsInfo(BaseModel):
    """
    The channels of an observation: the velocities of the first and the
    last (km/s), their width (km/s) and their number.
    """
    first: float
    last: float
    step: float
    size: int


class SamplingInfo(BaseModel):
    """
    The sampling of an observation alone, as far as the library can make
    it (null for what it has not, or cannot be made): its field on the
    sky, its channels, its slit, and its regions and their number (of
    those of a setup, no slit and no map of the regions).
    """
    field: FieldInfo | None
    channels: ChannelsInfo | None
    slit: SlitInfo | None
    regions: RegionMapInfo | None
    nregions: int | None


class DataErrorsInfo(BaseModel):
    """
    The errors of a data item of an observation, as the fits of a setup
    count them (see DataErrors): the name of the item, its unit (null
    without one), whether it has errors, and whether its values count
    with a noise of 1 in its unit.
    """
    item: str
    unit: str | None
    given: bool
    unit_noise: bool


class SetupInfo(BaseModel):
    """
    A setup as the library describes it (see Setups.describe): its
    parameters, in the order of the library, its problems ({severity,
    path, message}; paths in the setup), the sampling of each of its
    observations as a fit makes it (the data win), in their order, why
    it cannot be fitted (no fitter, or no data), if it cannot, and the
    errors of the data of each of its observations, in their order (null
    for one without data, and for all of a setup of mock data); and the
    expressions of its derived values, by name, and the options of its
    priors on several parameters.
    """
    parameters: list[SetupParamInfo]
    problems: list[Problem]
    observations: list[SamplingInfo] = []
    fit_refusal: str | None = None
    errors: list[list[DataErrorsInfo] | None] = []
    derived: dict[str, str] = {}
    joint_priors: list[dict[str, Any]] = []


class ChangesRequest(BaseModel):
    """
    The recipe of a fit (the path of a setup, or the folder of a run,
    relative to the workspace), and the run that it is compared with,
    by its folder, or while it waits for one, by the id of its job
    (see Setups.changes).
    """
    path: str
    since: str


class ChangeInfo(BaseModel):
    """
    An option that differs between two recipes (see Change): its path in
    them, the type of the piece that each key of it is an option of, and
    its values before and after (null: absent).
    """
    path: list[str | int]
    owners: list[str | None]
    before: Any
    after: Any


class RecipeFileInfo(BaseModel):
    """
    A file that a recipe names: its name relative to the recipe
    (e.g. 'data/cube.fits') and its size (bytes).
    """
    name: str
    size: int


class RecipeInfo(BaseModel):
    """
    The recipe of a fit to export (see Recipe): its name, what runs it
    in its folder, and the files that it names.
    """
    name: str
    command: str
    files: list[RecipeFileInfo]


class SetupFluxesRequest(BaseModel):
    """
    A setup whose fluxes to give at the starts of its parameters
    (see Renders.setup_fluxes): as SetupRequest (without its options,
    as its file has it: e.g. the best fit of a run, its
    fit/restart.yaml), with the index of its observation that sees it.
    """
    path: str
    setup: dict[str, Any] | None = None
    observation: int = 0


class SetupCurvesRequest(BaseModel):
    """
    A setup whose curves to give at the starts of its parameters
    (see Renders.setup_curves): as SetupRequest, with the index of its
    galaxy whose they are.
    """
    path: str
    setup: dict[str, Any]
    galaxy: int = Field(0, ge=0)


class SetupObservedRequest(SetupFluxesRequest):
    """
    A setup to observe at the starts of its parameters
    (see Renders.setup_observed), with the part of its model whose light
    to see alone, by name (one of those of ObservedInfo; null: all of
    it).
    """
    part: str | None = None


class PartFluxInfo(BaseModel):
    """
    The flux of a component (see PartFlux): its galaxy and its name
    (null without names), its line (null of a component of one, or of
    none), its flux, and its flux without the dust that dims it (null
    without dust, or if it cannot be left out).
    """
    galaxy: str | None
    component: str | None
    line: str | None
    flux: float
    undimmed: float | None


class FluxesInfo(BaseModel):
    """
    The fluxes of the light that an observation sees, summed over its
    field and its channels (see Fluxes): their unit ('' if its data have
    none), that of all of it, and those of its parts.
    """
    unit: str
    total: float
    parts: list[PartFluxInfo]


class DeviceInfo(BaseModel):
    """
    A device of the machine of the server that evaluates models: the
    configuration of its driver (the section 'driver' of a setup that
    runs on it), its name, and of a graphics card, its memory and how
    much of it is free (bytes; null if not known).
    """
    driver: dict[str, Any]
    name: str
    memory: int | None
    free: int | None


class LensViewRequest(BaseModel):
    """
    A lens to view (see Lenses.view): as LensRequest, with the
    properties of its parameters (by the names of the lens), the number
    of points across the field, its half-width and its centre (x and y;
    arcsec; by default, fitted to the lens), and the pieces hidden in it
    (by index).
    """
    project: str
    lens: dict[str, Any]
    properties: dict[str, Any]
    size: int = Field(96, ge=16, le=256)
    half: float | None = Field(None, gt=0)
    centre: tuple[float, float] | None = None
    hidden: list[int] = []


class LensViewInfo(BaseModel):
    """
    What a lens makes of a source behind it (see Lenses.view and
    LensView): the half-width and the centre of the field (arcsec), the
    redshift of the source it is of (None: at D_ls / D_s = 1), the
    points across it, the deflection at each (arcsec, row-major, y up),
    the critical curves and the caustics (lists of [x, y]), and the
    pieces left out of it.
    """
    half: float
    centre: tuple[float, float]
    source_redshift: float | None
    size: int
    alpha_x: list[float]
    alpha_y: list[float]
    critical: list[list[list[float]]]
    caustics: list[list[list[float]]]
    left_out: list[str]


class GalaxyVolumeRequest(BaseModel):
    """
    A galaxy to render in 3d (see Renders.volume): as
    GalaxyRenderRequest, but always face-on.
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    size: int = 96
    label: str | None = None


class GalaxyExtraRequest(BaseModel):
    """
    An extra output of a galaxy to render (see Renders.extra): as
    GalaxyRenderRequest, with the name and the ids of the output
    (see the list of a render of the galaxy).
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    name: str
    ids: dict[str, str] = {}
    view: Literal['sky', 'face-on', 'edge-on'] = 'sky'
    size: int = 160
    label: str | None = None


class GalaxyRenderRequest(BaseModel):
    """
    A galaxy to render (see Renders.galaxy): the project of its piece,
    its options (its files relative to the project), the values of its
    parameters (numbers, or lists of them for vectors; the defaults for
    those not given), how it is seen ('sky', 'face-on' or 'edge-on'),
    the pixels across, and the width and the centre of its field
    (arcsec; x and y as the model measures them), if given (by default,
    about the galaxy, and as wide as it); and what it is, for the
    pages that show the renders that run long (e.g. the name of its
    piece).
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    view: Literal['sky', 'face-on', 'edge-on'] = 'sky'
    size: int = 160
    field: float | None = None
    centre: tuple[float, float] | None = None
    label: str | None = None


class ObservedRequest(BaseModel):
    """
    A galaxy to observe (see Renders.observed): the project of its
    piece, its options and the values of its parameters (as a galaxy to
    render; the defaults for those not given, also of the observation),
    the observation of the project that sees it, by name, or its options
    (e.g. as it is edited), and the dataset it is paired with, if any (a
    piece of the project by name, or its options); a shift of the galaxy
    on the sky, if any (x, y; arcsec: e.g. as it is dragged in a
    picture; see Renders.observed); whether its model is given with the
    noise of the observation too, if it has one; and what the galaxy is,
    for the pages that show the renders that run long.
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    observation: str | dict[str, Any]
    dataset: str | dict[str, Any] | None = None
    shift: tuple[float, float] | None = None
    noise: bool = False
    label: str | None = None


class RenderInfo(BaseModel):
    """
    A render that runs long (see RenderPool): its id, what it renders
    (e.g. "galaxy ngc2403"), its kind ('galaxy', 'cube' or 'observed'),
    the stage it has reached (e.g. 'evaluating') and the seconds since
    it started.
    """
    id: str
    what: str
    kind: str
    stage: str
    elapsed: float


class ObservedArrayInfo(BaseModel):
    """
    An array of a galaxy observed: its kind ('model', 'mock', the model
    with the noise of the observation, 'data' or 'error', and of a setup
    'residual' and 'wresidual': the data minus the model, and over the
    noise the fit counts), its item (e.g. 'spectra',
    'brightness', 'moment1'), the path the views of cubes take it at
    (its array 0; a map, a cube of one channel; kept for a while,
    see Views.put; of a model, see /views/fits), its shape in the order
    of the model (nx, ny, nchannels: 1 for a map), the unit of its
    values ('' if unknown), and its pixels on the sky: their size (x, y;
    arcsec) and the pixel (x, y; 0-based) that the model measures
    positions from.
    """
    kind: str
    item: str
    path: str
    shape: list[int]
    unit: str
    step: list[float]
    rpix: list[float]


class PlacementInfo(BaseModel):
    """
    Where a galaxy is for an observation (see Placement): its centre (x,
    y; arcsec), its position angle (degrees), the least and the greatest
    of those of its rings (null if they have one), its systemic velocity
    as the channels measure it (km/s) and the name of its parameter, and
    whether they are in the field and in the channels of the observation
    (null for what it or the galaxy has not).
    """
    centre: tuple[float, float] | None
    posa: float | None
    posa_range: tuple[float, float] | None
    velocity: float | None
    vsys: str | None
    in_field: bool | None
    in_channels: bool | None


class RunCurvesRequest(BaseModel):
    """
    A run whose curves to give (see Renders.run_curves): its folder,
    relative to the workspace, the index of its galaxy whose they are,
    and the most samples of its parameters of their bands.
    """
    run: str
    galaxy: int = Field(0, ge=0)
    samples: int = Field(100, ge=1, le=1000)


class MassScaleInfo(BaseModel):
    """
    A scale of a component of the mass of a galaxy (see MassScale): the
    name of the component, that of the scale ('m200c_halo', or
    'mass_gas'), its unit, its value (none if the component has none),
    the radius that a mass is within (arcsec; none: a scale of a halo),
    and of a fit, its errors below and above (none if it has none).
    """
    component: str
    name: str
    unit: str
    value: float | None
    within: float | None
    below: float | None
    above: float | None


class FitCurvesInfo(BaseModel):
    """
    The curves of a galaxy of a fit, of a run at its best fit or of a
    setup at its starts (see FitCurves): 'radius' (arcsec) and each
    curve, by name (none where not defined); the 16th and the 84th
    percentiles of each at its radii, of nsamples samples of the
    parameters of the run (none without any); the problems of the curves
    that failed; and the scales of the components of its mass.
    """
    curves: dict[str, list[float | None]]
    low: dict[str, list[float | None]]
    high: dict[str, list[float | None]]
    nsamples: int
    problems: list[str]
    masses: list[MassScaleInfo]


class RotationInfo(BaseModel):
    """
    The rotation of a galaxy along its major axis, as an observation
    sees it (see Rotation): at positions along the axis (arcsec from its
    centre, positive towards its position angle), its systemic velocity
    and its rotation on the line of sight, where its lines land on the
    channels (km/s).
    """
    positions: list[float]
    velocities: list[float]


class ObservationMeritsInfo(BaseModel):
    """
    The merits of an observation of a setup evaluated: its label, and
    the reduced chi-square of its data (null without data).
    """
    label: str
    reduced_chi2: float | None


class MeritsInfo(BaseModel):
    """
    The merits of a setup evaluated (see Merits): the reduced chi-square
    of the data of its observations with data, as a fit counts it (null
    where not defined), and those of each of its observations, in their
    order.
    """
    reduced_chi2: float | None
    observations: list[ObservationMeritsInfo]


class ObservedInfo(BaseModel):
    """
    A galaxy as an observation of its project sees it: the type of the
    observation (e.g. 'pixel_spectra'), its arrays (the model of each
    item, and the data and errors of the data, if it has them), the
    warnings of the library as it set them up, the lines of the galaxy
    in its cube, by name, if they are known, which the moments can be
    about (see /views/moments), the rotation of its pixels on the sky
    (the position angle of their y axis; degrees), the axes of its PSF
    (see PSFViewInfo; null without one), where the galaxy is for it (of
    a setup, its first galaxy the observation sees; null without one),
    and of a setup, the rotation of that galaxy along its major axis
    (null if it has none, or is lensed), its merits (null without data)
    and the names of the parts of its model that can be seen alone (its
    galaxies and their components, if several; see
    SetupObservedRequest); and the velocities of its channels (km/s;
    null without a spectral axis), and the channel in the middle of the
    light of its data (null without a cube of data).
    """
    type: str
    arrays: list[ObservedArrayInfo]
    notes: list[str]
    lines: list[str]
    rota: float
    psf: tuple[float, float, float | None] | None = None
    placement: PlacementInfo | None = None
    rotation: RotationInfo | None = None
    merits: MeritsInfo | None = None
    parts: list[str] = []
    velocities: list[float] | None = None
    middle: int | None = None


class FittedDatasetInfo(BaseModel):
    """
    A dataset that a run fitted: the index of its observation, and its
    name (null: it is in place, in the setup).
    """
    observation: int
    name: str | None


class FittedRunInfo(BaseModel):
    """
    A run of a fit (see Comparisons.fitted): its folder (relative to the
    workspace), its setup and number, the datasets that it fitted, its
    status (see RunInfo), whether it has a result, and when it was made.
    """
    run: str
    setup: str
    number: int
    datasets: list[FittedDatasetInfo]
    status: str
    has_result: bool
    created: str


class DatasetPictureRequest(BaseModel):
    """
    A dataset of a project to draw small (see Datasets.picture): the
    project, the dataset (a piece of the project by name, or its
    options) and the most pixels across.
    """
    project: str
    dataset: str | dict[str, Any]
    size: int = Field(64, ge=2, le=256)


class DatasetMapRequest(BaseModel):
    """
    A map of a dataset of a project to look at (see Datasets.map): the
    project, the dataset (a piece of the project by name, or its
    options) and the name of its item (e.g. 'moment1').
    """
    project: str
    dataset: str | dict[str, Any]
    item: str


class DatasetMomentsRequest(BaseModel):
    """
    A dataset of a cube of a project to measure the quick moment maps of
    (see Datasets.moments): the project, the dataset (a piece of the
    project by name, or its options), the signal-to-noise ratio of the
    seeds of the mask of its signal (0: all its voxels), the method, and
    the range of its channels (the first and the last, inclusive; null:
    all).
    """
    project: str
    dataset: str | dict[str, Any]
    snr: float = 5
    method: Literal['moments', 'gauss_hermite'] = 'moments'
    channels: tuple[int, int] | None = None


class DatasetPictureInfo(BaseModel):
    """
    A dataset drawn small (see DatasetPicture): the name of its map
    drawn, what it is ('light' or 'velocity', centred on its median),
    its width and height (pixels), the height of its pixels over their
    width on the sky, and its values row by row (numpy order; null where
    it has none).
    """
    key: str
    kind: Literal['light', 'velocity']
    width: int
    height: int
    pixel_ratio: float
    values: list[float | None]


class DatasetGivesInfo(BaseModel):
    """
    What a dataset gives an observation of a kind, to copy into it: the
    type of that kind, the options of its sampling (null for one that is
    only taken from the data, e.g. their regions), and its PSF (the
    Gaussian of the beam of the data; null if they have none, or one for
    each channel, with why in psf_note).
    """
    type: str
    sampling: dict[str, Any]
    psf: dict[str, Any] | None
    psf_note: str | None


class CubeRenderInfo(BaseModel):
    """
    The cube of a galaxy rendered (see Renders.cube): the path the views
    of cubes take it at (its array 0; kept for a while, see Views.put),
    its shape in the order of the model (nx, ny, nchannels), the unit of
    the coordinates of its channels (km/s), the size of its pixels
    (arcsec), where the galaxy is for it, and its rotation along its
    major axis (null if it has none), as of a setup's observation (see
    ObservedInfo).
    """
    path: str
    shape: list[int]
    unit: str
    step: float
    placement: PlacementInfo
    rotation: RotationInfo | None = None


class PSFRequest(BaseModel):
    """
    A PSF to draw: the project of its piece, its options (its files
    relative to the project), and the size of the pixels (x, y; arcsec;
    none: of its own scale).
    """
    project: str
    options: dict[str, Any]
    step: tuple[float, float] | None = None


class LSFRequest(BaseModel):
    """
    An LSF to draw: the project of its piece, its options (its files
    relative to the project), the width of the channels (none: of its
    own scale), the rest of the line it is drawn at
    (e.g. '6562.8 Angstrom'; widths in a unit of wavelength or frequency
    need it), the unit of the channels: km/s (velocities) by default, or
    another, which draws it as its widths give it (e.g. 'Angstrom', or
    'pix': channels of the data; without a rest), and the width of the
    channels of the data, which its widths in pixels and its Hanning
    smoothing are of (none: those it is drawn on).
    """
    project: str
    options: dict[str, Any]
    step: float | None = None
    rest: str | None = None
    unit: str | None = None
    channel: float | None = None


class PSFViewInfo(BaseModel):
    """
    A PSF drawn on pixels (see Responses.psf): its values (rows of y,
    from the bottom; they sum to 1), the size of the pixels (x, y;
    arcsec), the solid angle of its beam (arcsec^2) and the full width
    at half maximum of the circular Gaussian of that beam (arcsec; none
    for a point), and its full widths at half maximum along its major
    and minor axes (arcsec) and the position angle of its major axis
    (degrees; none if round), as measured (none for a point).
    """
    values: list[list[float]]
    step: tuple[float, float]
    beam_area: float | None
    fwhm: float | None
    axes: tuple[float, float, float | None] | None


class LSFViewInfo(BaseModel):
    """
    An LSF drawn on channels (see Responses.lsf): its values (they sum
    to 1), the width of the channels, its full width at half maximum
    (none for a point), and the unit of both (e.g. 'km/s').
    """
    values: list[float]
    step: float
    fwhm: float | None
    unit: str


class FileEntry(BaseModel):
    """
    A file of a folder: its name, its size (bytes), and whether it is a
    file of data that GBKFIT reads (FITS).
    """
    name: str
    size: int
    data: bool


class FolderInfo(BaseModel):
    """
    A folder: its path, and its folders and files (but the hidden ones),
    by name.
    """
    path: str
    folders: list[str]
    files: list[FileEntry]


class ArrayProblem(Problem):
    """
    A problem of an array of a file (see gbkfit's describe_fits): an
    error (a dataset of it refuses it) or a warning (it is read as FITS
    says, but may not be meant), the option of a dataset of it that
    fixes it (e.g. ['spectral', 'unit']; [] if none) and its message
    (e.g. "CUNIT3 'KMS' invalid").
    """


class DatasetRequest(BaseModel):
    """
    A dataset to check: the project of its piece, and its options (its
    files relative to the project).
    """
    project: str
    dataset: dict[str, Any]


class ChannelVelocities(BaseModel):
    """
    The velocities of the first and last channels of a spectral axis
    (km/s), and their convention.
    """
    convention: Literal['radio', 'optical', 'relativistic', 'log']
    first: float
    last: float


class ArrayInfo(BaseModel):
    """
    An array of a file of data (e.g. an HDU of a FITS file), from its
    header: its index and name in the file, its shape and the types and
    units of its axes as written (CTYPE and CUNIT; '' none), in the
    order of the model (x, y, then the spectral axis), the unit of its
    values, the size of its pixels in that order (arcsec, and km/s along
    a velocity axis; the spatial ones alone while its spectral axis
    cannot be read, e.g. velocities of no convention or wavelengths
    without a rest; none if its header has no coordinates on the sky),
    the pixel (x, y; 0-based) that the model measures positions on the
    sky from (its reference pixel; none without coordinates), its beam
    (bmaj and bmin in arcsec, bpa in degrees; lists for a beam of each
    channel), the noise of its values that its header states (keyword
    RMS or NOISE), whether its header leaves it open whether its
    velocities are radio or optical, its problems, each at the option of
    a dataset of it that fixes it (see ArrayProblem), what its values
    are as errors, if its header states it ('sigma', 'variance' or
    'inverse_variance'; see gbkfit's HDUDescription.error_kind), or what
    those other than 0 mark as a mask ('valid' or 'invalid' values;
    see its mask_kind), and the rest of its spectral axis
    (e.g. '6562.8 Angstrom': its header's, RESTWAV or RESTFRQ, or that
    given; none if none, or while the axis cannot be read), and what the
    values of its spectral axis are, as GBKFIT reads them, the medium of
    its wavelengths (see gbkfit's spectral_quantity; none without one),
    the velocities of its channels (none while the axis cannot be read),
    the first and the last value of its spectral axis as its header
    writes them (see gbkfit's HDUDescription.spectral_values), and the
    names of its images, of an array of several of which a
    dataset takes one ('' for one without; none of an array of one, or
    of a cube; see gbkfit's HDUDescription.planes).
    """
    index: int
    name: str
    shape: list[int]
    axes: list[str]
    axis_units: list[str]
    unit: str | None
    step: list[float] | None
    rpix: list[float] | None = None
    beam: dict[str, float | list[float]] | None
    rms: float | None
    ambiguous_velocity: bool
    problems: list[ArrayProblem]
    holds: Literal['sigma', 'variance', 'inverse_variance'] | None = None
    marks: Literal['valid', 'invalid'] | None = None
    rest: str | None = None
    spectral_quantity: Literal['wavelength', 'frequency', 'velocity'] \
        | None = None
    spectral_medium: Literal['vacuum', 'air'] | None = None
    spectral_values: list[float] | None = None
    velocities: ChannelVelocities | None = None
    planes: list[str] = []


class SpectrumView(BaseModel):
    """
    The spectrum of a pixel of a cube: its values (none where it has
    none), and the coordinates of its channels along its spectral axis
    and their unit (km/s for velocities, GHz for frequencies, micron for
    wavelengths; none if its header does not give them).
    """
    values: list[float | None]
    spectral: list[float] | None
    unit: str | None


class ProfilesView(BaseModel):
    """
    The global profiles of the data of an observation and its model
    (see Profiles): the sum of each in each channel over the npixels
    pixels of the footprint of the signal of the data (none where it has
    none), and the error of that of the data (none without errors); and
    the coordinates of the channels and their unit (as SpectrumView).
    """
    data: list[float | None]
    model: list[float | None]
    error: list[float | None] | None
    npixels: int
    spectral: list[float] | None
    unit: str | None


class RunInfo(BaseModel):
    """
    A run: its manifest (see gbkfit.outputs), and if it is a run of a
    setup of a project, the dataset of each observation it fitted, by
    name (None: an observation without data, or with data in place). The
    status of an interrupted run that was paused, which is to go on, is
    'paused'.
    """
    path: str
    task: str
    options: dict[str, Any]
    status: str
    gbkfit_version: str
    created: str
    updated: str
    products: list[dict[str, Any]]
    datasets: list[str | None] = []


class JobRequest(BaseModel):
    """
    A job to run: its task, and the options of the task
    (see gbkfit.tasks), with their paths relative to the workspace. eval
    and fit need a configuration ('config'), and write their run in the
    runs of its setup, unless they give its folder ('output_dir');
    resume needs the folder of the run of the fit ('output_dir'); prep
    needs the folder of the prepared files ('output_dir'), where they
    are kept as imported files are (an identical file is reused; a name
    taken is numbered), and how they were prepared is recorded
    (see PreparationInfo). A job of prep can be a preview: its files
    stay apart, to be looked at, until kept (POST /jobs/{id}/keep);
    previews not kept are removed in time.
    """
    task: Literal[TASKS]
    options: dict[str, Any] = {}
    preview: bool = False


class JobInfo(BaseModel):
    """
    A job: its id, task and options, whether it is a preview of prep not
    kept, its state, its run, the files that a job of prep prepared (by
    the options of their files, e.g. file_d; of moment maps, a list, one
    for each map, None for a file not prepared; none for a preview
    removed), when it was created, started and ended, the exit status
    of its process, and the end of its log.
    """
    id: str
    task: str
    options: dict[str, Any]
    created: str
    preview: bool
    state: Literal[
        'queued', 'running', 'complete', 'failed', 'stopped', 'cancelled']
    run: str | None
    files: dict[str, str | list[str | None]] | None
    started: str | None
    ended: str | None
    status: int | None
    output: str


class RunningInfo(BaseModel):
    """
    A run that is running: its folder, when it was created, and the last
    report of its progress (of a fit; null before its first).
    """
    run: str
    created: str
    report: dict[str, Any] | None


class PreparationInfo(BaseModel):
    """
    How a file of data was prepared, by a job of prep or the command
    line (see gbkfit.tasks.prep.Preparation): the task, its options
    (their files: a path, or {file, hdu}; of moment maps, lists), the
    files it prepared (by the options of their files, as those of a
    job), with their paths relative to the workspace, and when
    (ISO 8601, UTC).
    """
    task: str
    options: dict[str, Any]
    files: dict[str, str | list[str | None]]
    time: str


class PreferencesInfo(BaseModel):
    """
    The preferences of the user (of the pages, e.g. the theme of the
    Studio): their values by name, and the file they are kept in, in
    the folder of the user.
    """
    file: str
    values: dict[str, Any]


class HeaderInfo(BaseModel):
    """
    The header of an array (an HDU) of a file of data, as it is in the
    file: its cards, as lines of text.
    """
    cards: list[str]


class SessionRequest(BaseModel):
    """A live session to open: its configuration (its path)."""
    config: str


class SessionInfo(BaseModel):
    """
    A live session: its id, its configuration, its free parameters (by
    element name), with their properties (e.g. their values, min and
    max), and whether it has data (and so residuals and a chi-square).
    """
    id: str
    config: str
    free: dict[str, dict[str, Any]]
    data: bool


class CheckRequest(BaseModel):
    """
    The text of a file to check (e.g. not saved yet), and its path.
    """
    path: str
    text: str


class Diagnostic(BaseModel):
    """A problem of a text: its line (from 1), severity and message."""
    line: int
    severity: Literal['error', 'warning']
    message: str


class CheckResult(BaseModel):
    """The problems of a text (see the checker of the server)."""
    diagnostics: list[Diagnostic]


class ProjectRequest(BaseModel):
    """A project to create or to migrate: its folder (its path)."""
    path: str


class ImportRequest(BaseModel):
    """
    A file of data of the workspace to copy into a project: the project,
    and the path of the file.
    """
    project: str
    path: str


class PieceContent(BaseModel):
    """The content of a piece (its options; e.g. those of a dataset)."""
    content: dict[str, Any]


class PieceRequest(BaseModel):
    """
    A piece (or a setup) to create: its project, its folder
    (e.g. galaxies, psfs or setups), its name (its path in the folder,
    without .yaml), and its content (its options); by default, that of
    the template of its folder.
    """
    project: str
    folder: str
    name: str
    content: dict[str, Any] | None = None
