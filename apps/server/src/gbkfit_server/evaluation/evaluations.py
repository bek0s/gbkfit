"""
The evaluations of the server (see Evaluations). Models, files of data
and datasets are looked at in views. Their cubes are kept in memory for
the next views.
"""

import asyncio
import os
import tempfile
from collections.abc import Sequence
from typing import Annotated

import numpy as np
from pydantic import Field

import gbkfit.outputs
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Model
from gbkfit_server.rendering.pool import Renderer
from gbkfit_server.shared_work import Gone, SharedWork
from gbkfit_server.views.answers import Views
from gbkfit_server.views.cube_store import CubeStore
from gbkfit_server.views.cubes import ArrayKind, Cube, Cubes
from gbkfit_server.views.cut import CutView, CutViews, cut, joined
from gbkfit_server.views.requests import (
    AnyView,
    MomentsRequest,
    ProfilesRequest,
)
from gbkfit_server.views.sources import DataFileSource, DatasetSource
from gbkfit_server.workspace.subjects import (
    GalaxyAlone,
    GalaxyThrough,
    RunModel,
    SetupModel,
    Subject,
)
from gbkfit_server.workspace.workspace import Workspace

from .evaluated import EvaluatedCubes, EvaluatedViews, Evaluation
from .subjects import (
    cubes_key,
    evaluation_task,
    model_name,
    title_of,
    views_task,
)


__all__ = [
    'EvaluationRequest',
    'Evaluations',
    'FitsRequest',
    'ViewsRequest'
]


class EvaluationRequest(Model):
    """A model to evaluate through its observation."""
    of: Subject
    views: tuple[AnyView, ...] = ()
    """The views to return with the evaluation."""


class FitsRequest(Model):
    """A request for an array of an evaluation as a FITS file."""
    of: Subject
    item: str
    kind: ArrayKind = 'model'


# What can be looked at: a subject, or data. The subjects are repeated
# here, because a discriminator does not work with a union in a union.
type Source = Annotated[
    GalaxyAlone | GalaxyThrough | SetupModel | RunModel
    | DataFileSource | DatasetSource, Field(discriminator='kind')]


class ViewsRequest(Model):
    """A request for views of a model or of data."""
    of: Source
    views: tuple[AnyView, ...] = Field(min_length=1)


class Evaluations:
    """
    The evaluations of the models of a workspace, and the views of these
    models and of the data in the workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    renders : Renderer
        The object that evaluates the models.
    nbytes : int
        How many bytes of cubes are kept in memory at most.
    """

    def __init__(
            self, workspace: Workspace, renders: Renderer, nbytes: int):
        self._workspace = workspace
        self._renders = renders
        self._store = CubeStore(nbytes)
        self._answers = SharedWork[EvaluatedViews]()

    async def evaluation(
            self, request: EvaluationRequest, gone: Gone
    ) -> tuple[Evaluation, dict[str, np.ndarray]]:
        """
        Return an evaluation with views of it, and the arrays of the
        views.

        The views are cut in the worker, and only they are sent to the
        server, because the cubes are much larger. The cubes are sent
        when the same subject is looked at again (see views), or when a
        view is masked by another subject.

        Parameters
        ----------
        request : EvaluationRequest
            The subject and the views.
        gone : Gone
            A function that waits until the client goes away. The
            evaluation is then cancelled, unless another client waits
            for it.

        Raises
        ------
        ServiceError
            If the subject cannot be evaluated (see subjects.evaluate).
        Cancelled
            If the evaluation was cancelled.
        """
        key = cubes_key(request.of)
        if self._store.has(key) or any(
                _mask_of(view) is not None for view in request.views):
            cubes = await self._evaluated(request.of, gone)
            seen = cubes.with_views(
                await self._cut(cubes, request.views, gone))
        else:
            async def evaluate(gone: Gone) -> EvaluatedViews:
                return await self._renders.render(
                    views_task(request.of, request.views), gone)

            seen = await self._answers.result(
                (key, request.views), evaluate, gone)
        return seen.evaluation, seen.arrays

    async def views(
            self, request: ViewsRequest, gone: Gone
    ) -> tuple[Views, dict[str, np.ndarray]]:
        """
        Return views of a model, a file of data or a dataset, and the
        arrays of the views.

        Parameters
        ----------
        request : ViewsRequest
            The model or the data, and the views.
        gone : Gone
            A function that waits until the client goes away.

        Raises
        ------
        ServiceError
            If the model cannot be evaluated, or the data cannot be
            read.
        Cancelled
            If the evaluation was cancelled.
        """
        cubes = await self._cubes(request.of, gone)
        views, arrays = await self._cut(cubes, request.views, gone)
        return Views(revision=cubes.revision, views=views), arrays

    async def fits(self, request: FitsRequest, gone: Gone) -> bytes:
        """
        Return an array of an evaluation as a FITS file, with its world
        coordinates and the title of the subject.

        Parameters
        ----------
        request : FitsRequest
            The subject and the array.
        gone : Gone
            A function that waits until the client goes away.

        Raises
        ------
        ServiceError
            If the subject cannot be evaluated, or if it has no such
            array with pixels.
        Cancelled
            If the evaluation was cancelled.
        """
        cubes = await self._evaluated(request.of, gone)
        cube = cubes.items[cubes.item_name(request.item)].get(request.kind)
        if cube is None or cube.record is None:
            raise Invalid(
                f"no {request.kind} of '{request.item}' in pixels here")
        return await asyncio.to_thread(
            _fits_of, cube, request.kind, title_of(request.of))

    def release(self, unused: float) -> None:
        """Free the cubes that were not looked at for a time (s)."""
        self._store.release(unused)

    async def _cut(
            self, cubes: Cubes, requests: Sequence[AnyView], gone: Gone
    ) -> CutViews:
        """Cut views from cubes, all at the same time."""
        async def one(place: int, request: AnyView) -> CutView:
            mask_of = _mask_of(request)
            masking = None if mask_of is None \
                else await self._evaluated(mask_of, gone)
            return await asyncio.to_thread(
                cut, cubes, request, masking, f'{place}/')

        return joined(await asyncio.gather(*(
            one(place, request) for place, request in enumerate(requests))))

    async def _cubes(self, of: Source, gone: Gone) -> Cubes:
        """Return the cubes of a model or of data."""
        if not isinstance(of, (DataFileSource, DatasetSource)):
            return await self._evaluated(of, gone)

        async def read(_: Gone) -> Cubes:
            return await asyncio.to_thread(of.read, self._workspace)

        return await self._store.get(of.model_dump_json(), read, gone)

    async def _evaluated(self, subject: Subject, gone: Gone) -> EvaluatedCubes:
        """Return the cubes of a subject, from memory if possible."""
        async def evaluate(gone: Gone) -> Cubes:
            return await self._renders.render(evaluation_task(subject), gone)

        cubes = await self._store.get(
            cubes_key(subject), evaluate, gone, model_name(subject))
        assert isinstance(cubes, EvaluatedCubes)
        return cubes


def _mask_of(view: AnyView) -> Subject | None:
    """Return the subject whose data mask a view, if it is given."""
    return view.mask_of \
        if isinstance(view, (MomentsRequest, ProfilesRequest)) else None


def _fits_of(cube: Cube, kind: ArrayKind, title: str) -> bytes:
    """
    Return the FITS file of an array of an observation. The card GBKFOF
    of the file has the title of the subject.
    """
    with tempfile.TemporaryDirectory() as directory:
        filename = os.path.join(directory, 'cube.fits')
        gbkfit.outputs.write_fits(
            filename, cube.record,
            cards=dict(cube.cards)
            | gbkfit.outputs.provenance_cards('view', kind)
            | dict(GBKFOF=title))
        with open(filename, 'rb') as file:
            return file.read()
