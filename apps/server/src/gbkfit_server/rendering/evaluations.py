"""
The evaluations of models, and the views of these, of files of data and
of datasets (see Evaluations): each is kept in memory for the next
views of it.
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
from .pool import Renderer
from .subject_requests import SubjectRequest, SubjectViewsRequest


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
    """Those to answer with it: e.g. those on the screen."""


class FitsRequest(Model):
    """An array of an evaluation, as a FITS file."""
    of: Subject
    item: str
    kind: ArrayKind = 'model'


# What can be looked at: a subject or data, all in one union, as a
# discriminator does not look into another
type Source = Annotated[
    GalaxyAlone | GalaxyThrough | SetupModel | RunModel
    | DataFileSource | DatasetSource, Field(discriminator='kind')]


class ViewsRequest(Model):
    """Views to cut from a model or from data."""
    of: Source
    views: tuple[AnyView, ...] = Field(min_length=1)


class Evaluations:
    """
    The evaluations of the models of a workspace, and the views of what
    is in it.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    renders : Renderer
        What evaluates.
    nbytes : int
        The most bytes that are kept in memory for views.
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
        Return an evaluation with views of it, and their arrays. They
        are cut where it is evaluated: its cubes, which take far more,
        come here only once they are looked at again (see views).

        Parameters
        ----------
        request : EvaluationRequest
            What to evaluate, and its views.
        gone : Gone
            What waits until the client goes away: the evaluation is
            then cancelled, unless another waits for it.

        Raises
        ------
        ServiceError
            If it cannot be evaluated (see SubjectRequest.render).
        Cancelled
            If it was cancelled.
        """
        subject = SubjectRequest(request.of)
        if self._store.has(subject.cubes_key) or any(
                _mask_of(view) is not None for view in request.views):
            cubes = await self._evaluated(request.of, gone)
            seen = cubes.with_views(
                await self._cut(cubes, request.views, gone))
        else:
            async def evaluate(gone: Gone) -> EvaluatedViews:
                return await self._renders.render(
                    SubjectViewsRequest(subject, request.views), gone)

            seen = await self._answers.result(
                (subject.cubes_key, request.views), evaluate, gone)
        return seen.evaluation, seen.arrays

    async def views(
            self, request: ViewsRequest, gone: Gone
    ) -> tuple[Views, dict[str, np.ndarray]]:
        """
        Return views of a model, a file of data or a dataset, and their
        arrays.

        Parameters
        ----------
        request : ViewsRequest
            What to look at, and how.
        gone : Gone
            What waits until the client goes away.

        Raises
        ------
        ServiceError
            If it cannot be read or evaluated.
        Cancelled
            If its evaluation was cancelled.
        """
        cubes = await self._cubes(request.of, gone)
        views, arrays = await self._cut(cubes, request.views, gone)
        return Views(revision=cubes.revision, views=views), arrays

    async def fits(self, request: FitsRequest, gone: Gone) -> bytes:
        """
        Return an array of an evaluation as a FITS file, as the
        observation records it, with its world coordinates and what it
        is of.

        Parameters
        ----------
        request : FitsRequest
            The array.
        gone : Gone
            What waits until the client goes away.

        Raises
        ------
        ServiceError
            If it cannot be evaluated, or has no such array in pixels.
        Cancelled
            If its evaluation was cancelled.
        """
        cubes = await self._evaluated(request.of, gone)
        cube = cubes.items[cubes.item_name(request.item)].get(request.kind)
        if cube is None or cube.record is None:
            raise Invalid(
                f"no {request.kind} of '{request.item}' in pixels here")
        return await asyncio.to_thread(
            _fits_of, cube, request.kind, SubjectRequest(request.of).title)

    def release(self, unused: float) -> None:
        """Release what was not looked at for a time (s)."""
        self._store.release(unused)

    async def _cut(
            self, cubes: Cubes, requests: Sequence[AnyView], gone: Gone
    ) -> CutViews:
        """Cut views from cubes, all at once."""
        async def one(place: int, request: AnyView) -> CutView:
            mask_of = _mask_of(request)
            masking = None if mask_of is None \
                else await self._evaluated(mask_of, gone)
            return await asyncio.to_thread(
                cut, cubes, request, masking, f'{place}/')

        return joined(await asyncio.gather(*(
            one(place, request) for place, request in enumerate(requests))))

    async def _cubes(self, of: Source, gone: Gone) -> Cubes:
        """Return the cubes of something to look at."""
        if not isinstance(of, (DataFileSource, DatasetSource)):
            return await self._evaluated(of, gone)

        async def read(_: Gone) -> Cubes:
            return await asyncio.to_thread(of.read, self._workspace)

        return await self._store.get(of.model_dump_json(), read, gone)

    async def _evaluated(self, subject: Subject, gone: Gone) -> EvaluatedCubes:
        """Return the cubes of a subject, evaluated unless kept."""
        request = SubjectRequest(subject)

        async def evaluate(gone: Gone) -> Cubes:
            return await self._renders.render(request, gone)

        cubes = await self._store.get(
            request.cubes_key, evaluate, gone, request.name)
        assert isinstance(cubes, EvaluatedCubes)
        return cubes


def _mask_of(view: AnyView) -> Subject | None:
    """Return the subject whose data mask a view, if it is another."""
    return view.mask_of \
        if isinstance(view, (MomentsRequest, ProfilesRequest)) else None


def _fits_of(cube: Cube, kind: ArrayKind, title: str) -> bytes:
    """
    Return the FITS file of an array of an observation, whose card
    GBKFOF says what it is of.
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
