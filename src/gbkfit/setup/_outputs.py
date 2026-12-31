"""
The outputs of evaluations of setups, as products of runs
(see gbkfit.outputs): the models and residuals of the observations
(evaluation_outputs), and their data (data_outputs).
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import astropy.units
import numpy as np

from gbkfit.dataset import Data, Dataset
from gbkfit.driver import Driver
from gbkfit.model import Extra, Extras
from gbkfit.objective import Likelihood, Objective
from gbkfit.observation import (
    GroupPlan, HostModelData, Observation, ObservationGroup)
from gbkfit.observation.sky import ObservationSky
from gbkfit.outputs import Output, product_extension
from gbkfit.params import ParamValues


__all__ = [
    'data_outputs',
    'evaluation_outputs',
    'unlit',
    'warn_no_light',
    'warn_state_problems',
    'warn_value_problems'
]


_log = logging.getLogger(__name__)

# The light that a model must reach somewhere, over the largest of the
# data, to fall on them (see warn_no_light): more than what the Fourier
# transforms of a PSF or an LSF leave where there is none
_MIN_LIGHT = 1e-6

# The folders of the extra outputs by their ids, in this order
# (see _extra_output)
_EXTRA_FOLDERS = dict(
    observation='observations',
    plane='planes',
    galaxy='galaxies',
    group='groups',
    component='components')


def data_outputs(
        group_plan: GroupPlan, datasets: Sequence[Dataset | None]
) -> dict[str, Output]:
    """
    Return the data of the observations of a plan of a group as outputs,
    in the form the observations give them (see Observation.output):
    their values (kind 'data', NaN where masked) and errors ('error'),
    in their units, of each data item, and the images of their values
    and of their PSF that the observations make on their drivers
    ('data_image'; e.g. the dirty image and beam of visibilities,
    see Observation.images and psf_images), in
    observations/<observation>/<kind>/<item or image>.

    Parameters
    ----------
    group_plan : GroupPlan
        The plan of the group.
    datasets : Sequence
        The data of each observation, in their order, None for one
        without (see Likelihoods.datasets).

    Returns
    -------
    dict of str to Output
        The outputs, by path.
    """
    group = group_plan.group()
    outputs = []
    for i, (observation, dataset, driver) in enumerate(zip(
            group.observations(), datasets,
            group_plan.observation_drivers())):
        if dataset is None:
            continue
        name = group.observation_label(i)
        for key in observation.keys():
            item = dataset[key]
            unit, beam = item.unit(), item.beam()
            outputs.append(_observation_output(
                name, 'data', key,
                observation.output(item.data(), unit, beam)))
            if item.error() is not None:
                outputs.append(_observation_output(
                    name, 'error', key,
                    observation.output(item.error(), unit, beam)))
        weights = _weights(dataset)
        images = observation.images(
            driver, {key: dataset[key].data() for key in observation.keys()},
            weights, _units(dataset)) | observation.psf_images(driver, weights)
        outputs += [
            _observation_output(name, 'data_image', image, x, 'image')
            for image, x in images.items()]
    return {output.path: output for output in outputs}


def evaluation_outputs(
        group_plan: GroupPlan,
        datasets: Sequence[Dataset | None],
        objective: Objective | None,
        values: ParamValues,
        *,
        model: bool,
        residuals: bool,
        extra: bool = False
) -> dict[str, Output]:
    """
    Return the outputs of an evaluation of a plan of a group, by path,
    in the form the observations give them (their images made on their
    drivers), in observations/<observation>/<kind>/<item> of each data
    item.

    The models of every observation are kind 'model', with 'model_mask'
    and 'model_weight' (as the objective compares them, if given;
    see Objective.model_h). With them come a flux scale of several
    values of an observation (see ObservationSky), 'flux_scale'
    (observations/<observation>/flux_scale), of the shape of its spectra
    but their axis, and the images that the observations make of them
    ('model_image', in place of the item: the name of the image;
    see Observation.images) and of the data minus them
    ('residual_image'), with the weights of the data.

    The residuals of the observations that the objective compares
    (those with data) are data - model ('residual', in the unit of the
    data), the same over the noise of the data ('wresidual'), and the
    residuals of the fit, where they differ ('chi2_residual'). They need
    the objective; the values of the parameters must have those of the
    solved elements that it solves (see Setup.evaluate), which the
    models take.

    The extra outputs of the models, if asked for, are 'extra', with
    their titles and descriptions, in the folders of what they are of
    (e.g. observations/<observation>/galaxies/<galaxy>/<name>).

    It warns if no light of a model falls on its observation
    (see warn_no_light).

    Parameters
    ----------
    group_plan : GroupPlan
        The plan of the group.
    datasets : Sequence
        The data of each observation, in their order, None for one
        without (see Likelihoods.datasets), whose weights the images
        take.
    objective : Objective or None
        The objective of the group, which the residuals need, and whose
        models are the outputs (see Objective.model_h).
    values : ParamValues
        The values of the parameters of the evaluation.
    model : bool
        Whether to give the models (and their images and flux scales).
    residuals : bool
        Whether to give the residuals.
    extra : bool, optional
        Whether to give the extra outputs of the models; False by
        default (they can be large: e.g. the model cube of each
        component).

    Returns
    -------
    dict of str to Output
        The outputs, by path.

    Raises
    ------
    ValueError
        If the residuals are wanted without an objective.
    """
    if residuals and objective is None:
        raise ValueError("the residuals need an objective")
    if not (model or residuals):
        return {}
    extras = Extras() if extra else None
    # As the objective compares them, if any
    source = group_plan if objective is None else objective
    models = source.model_h(values, extras)
    warn_no_light(group_plan.group(), datasets, models)
    warn_state_problems(group_plan, values)
    outputs = []
    if model:
        outputs += _model_outputs(group_plan, datasets, values, models)
    if residuals:
        outputs += _residual_outputs(objective, values, models)
    outputs += [_extra_output(x) for x in extras or ()]
    return {output.path: output for output in outputs}


def warn_no_light(
        group: ObservationGroup,
        datasets: Sequence[Dataset | None],
        models: Sequence[HostModelData]
) -> None:
    """
    Log a warning for each observation of a group on which no light of
    its model falls (see unlit).
    """
    for message in unlit(group, datasets, models):
        _log.warning(message)


def warn_state_problems(group_plan: GroupPlan, values: ParamValues) -> None:
    """
    Log a warning for each problem of the states of the galaxies at the
    values of the parameters (see GroupPlan.state_problems).
    """
    for problem in group_plan.state_problems(values):
        _log.warning(str(problem))


def unlit(
        group: ObservationGroup,
        datasets: Sequence[Dataset | None],
        models: Sequence[HostModelData]
) -> list[str]:
    """
    Return a message for each observation of a group on which no light
    of its model falls (where it has data, if any): e.g. of a galaxy
    outside its field or its channels, which a fit cannot move into
    them.

    Parameters
    ----------
    group : ObservationGroup
        The group.
    datasets : Sequence
        The data of each observation, in their order, None for one
        without (see Likelihoods.datasets).
    models : Sequence
        The model data of each observation (see GroupPlan.model_h).

    Returns
    -------
    list of str
        The messages.
    """
    return [
        f"no light of the model falls on '{group.observation_label(i)}' · "
        f"check {_where_to_look(observation)}"
        for i, observation in enumerate(group.observations())
        if isinstance(observation, ObservationSky)
        and not _has_light(observation, datasets[i], models[i])]


def warn_value_problems(
        group: ObservationGroup, datasets: Sequence[Dataset | None]
) -> None:
    """
    Log a warning for each problem of the values of the data of a group
    (see Dataset.value_problems).

    Parameters
    ----------
    group : ObservationGroup
        The group.
    datasets : Sequence
        The data of each observation, in their order, None for one
        without (see Likelihoods.datasets).
    """
    for i, dataset in enumerate(datasets):
        for problem in [] if dataset is None else dataset.value_problems():
            _log.warning(
                f"data of '{group.observation_label(i)}': {problem.message}")


def _has_light(
        observation: ObservationSky,
        dataset: Dataset | None,
        model: HostModelData
) -> bool:
    """
    Return whether light of the model of an observation falls on it:
    whether its items of light reach _MIN_LIGHT of the data somewhere
    (or have any, without data), or those of velocities have any (their
    mask), of an observation without light.
    """
    light = observation.light_items()
    for key in light or model:
        item = model[key]
        seen = np.isfinite(item.data)
        if item.mask is not None:
            seen &= item.mask != 0
        least = 0
        if dataset is not None:
            data = np.abs(dataset[key].data())
            seen &= np.isfinite(data)
            least = _MIN_LIGHT * np.nanmax(data)
        if np.any(np.abs(item.data[seen]) > least if light else seen):
            return True
    return False


def _where_to_look(observation: ObservationSky) -> str:
    """
    Return the parameters that place light on an observation: of one
    with a spectral axis, vsys too, and its channels.
    """
    spectral = observation.spectral()
    if spectral is None:
        return 'xpos and ypos'
    if spectral.size() is None:
        return 'xpos, ypos and vsys'
    ends = spectral.rval() + spectral.step() * (
        np.array([0, spectral.size() - 1]) - spectral.rpix())
    return (f"xpos, ypos and vsys (channels: {min(ends):g} to "
            f"{max(ends):g} km/s)")


def _units(
        dataset: Dataset | None
) -> dict[str, astropy.units.UnitBase | None] | None:
    """
    Return the units of the data items of a dataset; None without data.
    """
    return None if dataset is None \
        else {key: x.unit() for key, x in dataset.items()}


def _weights(dataset: Dataset | None) -> dict[str, np.ndarray] | None:
    """
    Return the weights of the values of the data items of a dataset, 1 /
    error^2 (0 where they have none: Data makes their errors NaN); None
    without data or errors.
    """
    if dataset is None or any(x.error() is None for x in dataset.values()):
        return None
    return {
        key: np.where(np.isfinite(x.error()), 1 / x.error() ** 2, 0)
        for key, x in dataset.items()}


def _model_outputs(
        group_plan: GroupPlan,
        datasets: Sequence[Dataset | None],
        values: ParamValues,
        models: Sequence[HostModelData]
) -> list[Output]:
    """
    Return the models of the observations of a group (one for each), as
    outputs (see evaluation_outputs): of each data item, its values
    ('model', in the unit of the model), mask ('model_mask') and pixel
    weights ('model_weight'); then the images the observation makes of
    them, and its flux scale, if of several values ('flux_scale').
    """
    group = group_plan.group()
    outputs = []
    for i, model in enumerate(models):
        observation = group.observations()[i]
        name = group.observation_label(i)
        for key, item in model.items():
            outputs.append(_observation_output(
                name, 'model', key,
                observation.output(item.data, *observation.model_unit(key))))
            outputs += [
                _observation_output(
                    name, kind, key, observation.output(array))
                for kind, array in (
                    ('model_mask', item.mask),
                    ('model_weight', item.weights))
                if array is not None]
        outputs += _images(
            observation, datasets[i], group_plan.observation_drivers()[i],
            name, {key: item.data for key, item in model.items()})
        scale = _flux_scale_map(observation, values, model)
        if scale is not None:
            outputs.append(Output(
                f'observations/{name}/flux_scale{product_extension(scale)}',
                'flux_scale', scale, dict(observation=name)))
    return outputs


def _residual_outputs(
        objective: Objective,
        values: ParamValues,
        models: Sequence[HostModelData]
) -> list[Output]:
    """
    Return the residuals of the data items of the observations that an
    objective compares (see evaluation_outputs), of their models (those
    of each observation of the group) at the values of the parameters:
    data - model ('residual', in the unit of the data); over the noise
    of the data ('wresidual': the errors, with the fitted noise of the
    likelihood, if any, see Likelihood.noise; NaN where masked); and, of
    the items whose fit takes other residuals
    (see _fit_residual_differs), those of the fit, whose squares sum to
    its chi-square ('chi2_residual': whitened where the noise is
    correlated, times the weights; see Objective.residual_nddata_h), as
    data - model (0 where nothing counts).
    """
    group = objective.group()
    outputs = []
    # The residuals of the fit, of one evaluation of the objective, if
    # an item needs them; each is read once, into an output of its own
    fit = None
    for k, i in enumerate(objective.observations()):
        observation, model = group.observations()[i], models[i]
        name = group.observation_label(i)
        dataset = objective.datasets()[k]
        likelihood = objective.likelihoods().of(i)
        for key, item in model.items():
            data = dataset[key]
            residual = data.data() - item.data
            noise = likelihood.noise(key, data.error(), values)
            outputs += [
                _observation_output(
                    name, 'residual', key,
                    observation.output(residual, data.unit(), data.beam())),
                _observation_output(
                    name, 'wresidual', key,
                    observation.output(residual / noise))]
            if _fit_residual_differs(likelihood, data, item.weights):
                if fit is None:
                    fit = objective.residual_nddata_h(values)
                # The fit takes model - data
                outputs.append(_observation_output(
                    name, 'chi2_residual', key,
                    observation.output(-fit[k][key])))
    return outputs


def _fit_residual_differs(
        likelihood: Likelihood,
        data: Data,
        weights: np.ndarray | None
) -> bool:
    """
    Return whether the fit of a data item of an observation under its
    likelihood takes residuals of its own
    (see Likelihood.gives_residuals), other than its wresidual
    (see _residual_outputs): those of noise correlated in the data,
    whitened, or of a model with pixel weights (those of the item),
    times them.
    """
    correlated = (data.spatial_correlation() is not None
                  or data.spectral_correlation() is not None)
    return likelihood.gives_residuals() and (
        correlated or weights is not None)


def _flux_scale_map(
        observation: Observation,
        values: ParamValues,
        model: HostModelData
) -> np.ndarray | None:
    """
    Return the values of the flux scale of an observation of several
    values (see ObservationSky), of the shape of its model but the axis
    of the scale (e.g. an image of the scale of each spectrum of a
    cube); None for an observation without one.
    """
    if (flux_scale := observation.flux_scale()) is None \
            or flux_scale[1].axis is None:
        return None
    param, scale = flux_scale
    shape = list(model[scale.items[0]].data.shape)
    del shape[scale.axis]
    return np.reshape(values[param], shape)


def _images(
        observation: Observation,
        dataset: Dataset | None,
        driver: Driver,
        name: str,
        model: Mapping[str, np.ndarray]
) -> list[Output]:
    """
    Return the images that an observation (of the given name in the
    outputs) makes of its model ('model_image') and of its data, if any,
    minus the model ('residual_image'; see Observation.images), on its
    driver.
    """
    weights = _weights(dataset)
    units = _units(dataset)
    images = [
        _observation_output(name, 'model_image', image, x, 'image')
        for image, x in observation.images(
            driver, model, weights, units).items()]
    # An observation that makes no images of its model makes none of
    # the residual either
    if images and dataset is not None:
        residual = {key: dataset[key].data() - model[key] for key in model}
        images += [
            _observation_output(name, 'residual_image', image, x, 'image')
            for image, x in observation.images(
                driver, residual, weights, units).items()]
    return images


def _extra_output(extra: Extra) -> Output:
    """
    Return an extra output of a model (kind 'extra', with its ids and
    its name as the id 'name'), in the folders of the ids it has, in
    the order of _EXTRA_FOLDERS: observations/<observation>,
    planes/<plane> (behind lenses), galaxies/<galaxy>, groups/<group>
    and components/<component>, then <name>. One of the observation
    alone (e.g. the model cube) is in
    observations/<observation>/extra/<name>, as the folder of the
    observation holds its other outputs by kind.
    """
    folders = []
    for key, folder in _EXTRA_FOLDERS.items():
        if key in extra.ids:
            folders += [folder, extra.ids[key]]
    if set(extra.ids) == {'observation'}:
        folders.append('extra')
    return Output(
        '/'.join(folders + [f'{extra.name}{product_extension(extra.value)}']),
        'extra', extra.value, extra.ids | dict(name=extra.name),
        extra.title, extra.description)


def _observation_output(
        observation: str,
        kind: str,
        name: str,
        value: Any,
        id_name: str = 'item'
) -> Output:
    """
    Return an output of a kind of an observation, of a data item (or of
    another id: e.g. 'image'), in
    observations/<observation>/<kind>/<name>.
    """
    return Output(
        f'observations/{observation}/{kind}/{name}{product_extension(value)}',
        kind, value, {'observation': observation, id_name: name})
