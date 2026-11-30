"""
The outputs of evaluations of setups, as tasks write them as products of
runs (see gbkfit.outputs): the models and residuals of the observations
(evaluation_outputs), and their data (data_outputs).
"""

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import astropy.units
import numpy as np

from gbkfit.dataset import Data, Dataset
from gbkfit.driver import Driver
from gbkfit.model import Extra, Extras
from gbkfit.objective import Likelihood, Objective
from gbkfit.observation import GroupPlan, HostModelData, ModelItem, Observation
from gbkfit.outputs import Output, product_extension
from gbkfit.params import ParamValues


__all__ = [
    'data_outputs',
    'evaluation_outputs'
]


# The folders of the extra outputs by their ids, in this order (see
# _extra_output)
_EXTRA_FOLDERS = dict(
    observation='observations', plane='planes', galaxy='galaxies',
    group='groups', component='components')


def data_outputs(
        group_plan: GroupPlan, datasets: Sequence[Dataset | None]
) -> dict[str, Output]:
    """
    Return the data of the observations of a plan of a group (datasets:
    those of each observation, in their order, None for one without; see
    Likelihoods.datasets) as outputs (the images on the drivers of the
    observations), by path, in the form
    the observations give them (see Observation.output): their values
    (kind 'data', NaN where masked) and errors ('error'), in their units,
    of each data item, and the images of their values and of their PSF
    that the observations make ('data_image'; e.g. the dirty image and
    beam of visibilities, see Observation.images and psf_images), in
    observations/<observation>/<kind>/<item or image>.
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
            unit = item.unit()
            outputs.append(_observation_output(
                name, 'data', key, observation.output(item.data(), unit)))
            if item.error() is not None:
                outputs.append(_observation_output(
                    name, 'error', key,
                    observation.output(item.error(), unit)))
        weights = _weights(dataset)
        images = observation.images(
            driver, {key: dataset[key].data() for key in observation.keys()},
            weights, _units(dataset)) | observation.psf_images(driver, weights)
        outputs += [
            _observation_output(name, 'data_image', image, x, 'image')
            for image, x in images.items()]
    return {output.path: output for output in outputs}


def _units(dataset: Any) -> dict[str, Any] | None:
    """Return the units of the data items of a dataset; None without data."""
    return None if dataset is None \
        else {key: x.unit() for key, x in dataset.items()}


def _weights(dataset: Any) -> dict[str, np.ndarray] | None:
    """
    Return the weights of the values of the data items of a dataset, 1 /
    error^2 (0 where they have none); None without data or errors.
    """
    if dataset is None or any(x.error() is None for x in dataset.values()):
        return None
    with np.errstate(divide='ignore'):
        return {
            key: np.where(np.isfinite(x.error()), 1 / x.error() ** 2, 0)
            for key, x in dataset.items()}


def _unit(
        observation: Observation, key: str
) -> astropy.units.UnitBase | None:
    """
    Return the unit of the values of a data item of the model of an
    observation: that of its data, or without data, the unit its model
    has (e.g. the option unit on the sky; see Observation.model_unit);
    None otherwise.
    """
    return observation.model_unit(key)[0]


def evaluation_outputs(
        group_plan: GroupPlan,
        datasets: Sequence[Dataset | None],
        objective: Objective | None,
        values: ParamValues,
        model: bool,
        residuals: bool,
        extra: bool = True
) -> dict[str, Output]:
    """
    Return the outputs of an evaluation of a plan of a group, by path, in
    the form the observations give them (their images made on their
    drivers), in observations/<observation>/<kind>/<item> of each data
    item: the models of every observation (kind 'model'; 'model_mask' and
    'model_weight'; as the objective compares them, if given, see
    Objective.model_h), and the residuals of those that the objective
    compares (those with data): data - model ('residual', in the unit of
    the data), over the noise of the data ('wresidual'), and the
    residuals of the fit, where they differ ('chi2_residual'; see
    _residual_outputs). These need the objective; the values of the
    parameters must have
    those of the solved elements that it solves (see Setup.evaluate),
    which the models take. With the models, a flux scale of several
    values of an observation (see ObservationSky) is 'flux_scale'
    (observations/<observation>/flux_scale), of the shape of its spectra
    but their axis. With the models, the images that the
    observations make of them ('model_image', in place of the item: the
    name of the image; see Observation.images), and of the data minus
    them ('residual_image'), with the weights of the data. Unless left out
    (extra), the extra outputs of the models are 'extra', with their
    titles and descriptions (see _extra_output).

    Parameters
    ----------
    group_plan : GroupPlan
        The plan of the group.
    datasets : Sequence
        The data of each observation, in their order, None for one without
        (see Likelihoods.datasets), whose weights the images take.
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
        Whether to give the extra outputs of the models; True by default.

    Returns
    -------
    dict of str to Output
        The outputs, by path.

    Raises
    ------
    ValueError
        If the residuals are wanted without an objective.
    """
    group = group_plan.group()
    if residuals and objective is None:
        raise ValueError("the residuals need an objective")
    outputs = []
    extras = Extras() if extra else None
    # (as the objective compares them; the plan reuses its arrays of the
    # models, so copy them: the next evaluation would overwrite the
    # outputs)
    models = [] if not (model or residuals) \
        else objective.model_h(values, extras) if objective is not None \
        else copy.deepcopy(group_plan.model_h(values, extras))
    if model:
        for i, data_i in enumerate(models):
            observation = group.observations()[i]
            name = group.observation_label(i)
            for key, item in data_i.items():
                for kind, array in (
                        ('model', item.data), ('model_mask', item.mask),
                        ('model_weight', item.weights)):
                    if array is None:
                        continue
                    output = observation.output(
                        array,
                        _unit(observation, key) if kind == 'model' else None)
                    outputs.append(
                        _observation_output(name, kind, key, output))
            outputs += _images(
                observation, datasets[i],
                group_plan.observation_drivers()[i], name,
                {key: item.data for key, item in data_i.items()})
            if (scale := _flux_scale_map(observation, values, data_i)) \
                    is not None:
                outputs.append(Output(
                    f'observations/{name}/flux_scale.fits', 'flux_scale',
                    scale, dict(observation=name)))
    if residuals:
        outputs += _residual_outputs(objective, values, models)
    outputs += [_extra_output(x) for x in extras or ()]
    return {output.path: output for output in outputs}


def _residual_outputs(
        objective: Objective,
        values: ParamValues,
        models: Sequence[HostModelData]
) -> list[Output]:
    """
    Return the residuals of the data items of the observations that an
    objective compares (see evaluation_outputs), of their models (those of
    each observation of the group) at the values of the parameters: data -
    model ('residual', in the unit of the data); over the noise of the
    data ('wresidual': the errors, with the fitted noise of the
    likelihood, if any, see Likelihood.noise; NaN where masked);
    and, of the items whose fit takes other residuals (see
    _fit_residual_differs), those of the fit, whose squares sum to its
    chi-square ('chi2_residual': whitened where the noise is correlated,
    times the weights; see Objective.residual_nddata_h), as data - model
    (0 where nothing counts).
    """
    group = objective.group()
    outputs = []
    # (the residuals of the fit, of one evaluation of the objective, if an
    # item needs them; each is read once, into an output of its own)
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
                    observation.output(residual, data.unit())),
                _observation_output(
                    name, 'wresidual', key,
                    observation.output(residual / noise))]
            if _fit_residual_differs(likelihood, data, item):
                if fit is None:
                    fit = objective.residual_nddata_h(values)
                # (the fit takes model - data)
                outputs.append(_observation_output(
                    name, 'chi2_residual', key,
                    observation.output(-fit[k][key])))
    return outputs


def _fit_residual_differs(
        likelihood: Likelihood,
        item: Data,
        model: ModelItem[np.ndarray]
) -> bool:
    """
    Return whether the fit of a data item of an observation under its
    likelihood takes residuals of its own (see
    Likelihood.gives_residuals), other than its wresidual (see
    _residual_outputs): those of noise correlated in the data, whitened,
    or of a model (of the item) with pixel weights, times them.
    """
    correlated = item.spatial_correlation() is not None \
        or item.spectral_correlation() is not None
    return likelihood.gives_residuals() \
        and (correlated or model.weights is not None)


def _flux_scale_map(
        observation: Observation,
        values: ParamValues,
        model: HostModelData
) -> np.ndarray | None:
    """
    Return the values of the flux scale of an observation of several
    values (see ObservationSky), of the shape of its model but the axis of
    the scale (e.g. an image of the scale of each spectrum of a cube);
    None for an observation without one.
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
    # (an observation that makes no images of its model makes none of the
    # residual either)
    if images and dataset is not None:
        residual = {key: dataset[key].data() - model[key] for key in model}
        images += [
            _observation_output(name, 'residual_image', image, x, 'image')
            for image, x in observation.images(
                driver, residual, weights, units).items()]
    return images


def _extra_output(extra: Extra) -> Output:
    """
    Return an extra output of a model (kind 'extra', with its ids and its
    name as the id 'name'), in the folders of its ids (see
    _EXTRA_FOLDERS; e.g. observations/<observation>/galaxies/<galaxy>/
    components/<component>/<name>, or observations/<observation>/planes/
    <plane>/<name> of a plane behind lenses), or in observations/
    <observation>/extra/<name> if it is of the observation alone (e.g.
    the model cube; its folder holds the other outputs of the
    observation by kind).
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
    another id: e.g. 'image'), in observations/<observation>/<kind>/
    <name>.
    """
    return Output(
        f'observations/{observation}/{kind}/{name}{product_extension(value)}',
        kind, value, {'observation': observation, id_name: name})
