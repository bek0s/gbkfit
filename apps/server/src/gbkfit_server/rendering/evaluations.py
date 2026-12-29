"""
The evaluations of models, and the views of these, of files of data and
of datasets (see Evaluations): each is kept in memory for the next
views of it.
"""

import asyncio
import os
import tempfile
from collections.abc import Sequence
from typing import Annotated, Any

import numpy as np
from pydantic import Field

import gbkfit.outputs
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Model
from gbkfit_server.processes.shared_work import Gone
from gbkfit_server.views.answers import ViewAnswer, Views
from gbkfit_server.views.cube_store import CubeStore
from gbkfit_server.views.cubes import ArrayKind, Cubes
from gbkfit_server.views.cut import cut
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

from .evaluated import Evaluated, EvaluationFacts
from .pool import Renderer
from .subjects import SubjectRequest


__all__ = [
    'Evaluation',
    'EvaluationRequest',
    'Evaluations',
    'FitsRequest',
    'ViewsRequest'
]


class EvaluationRequest(Model):
    of: Subject
    views: tuple[AnyView, ...] = ()
    """Those to answer with it: e.g. those on the screen."""


class Evaluation(Views, EvaluationFacts):
    """
    A model evaluated through an observation, with the views asked for.
    """


class FitsRequest(Model):
    """An array of an evaluation, as a FITS file."""
    of: Subject
    item: str
    kind: ArrayKind = 'model'


# What can be looked at
type Source = Annotated[
    GalaxyAlone | GalaxyThrough | SetupModel | RunModel
    | DataFileSource | DatasetSource, Field(discriminator='kind')]


class ViewsRequest(Model):
    of: Source
    views: tuple[AnyView, ...] = Field(min_length=1)


class EvaluatedCubes(Cubes):
    """
    The cubes of an evaluation, with what is known of it.

    Parameters
    ----------
    of : str
        What it is of (see Cubes).
    evaluated : Evaluated
        The evaluation.

    Attributes
    ----------
    facts : EvaluationFacts
    """

    def __init__(self, of: str, evaluated: Evaluated):
        self.facts = evaluated.facts
        sky = self.facts.sky
        super().__init__(
            of, evaluated.items, evaluated.files,
            None if sky is None else sky.pixel_scale[0], evaluated.lines)


# What is said of a view, or of those of a call, and their arrays
type _View = tuple[ViewAnswer, dict[str, np.ndarray]]
type _Cut = tuple[tuple[ViewAnswer, ...], dict[str, np.ndarray]]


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

    async def evaluation(
            self, request: EvaluationRequest, gone: Gone
    ) -> tuple[Evaluation, dict[str, np.ndarray]]:
        """
        Return an evaluation with views of it, and their arrays.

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
        cubes = await self._evaluated(request.of, gone)
        views, arrays = await self._cut(cubes, request.views, gone)
        return Evaluation(
            source=cubes.source, views=views, **dict(cubes.facts)), arrays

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
        return Views(source=cubes.source, views=views), arrays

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
            _fits_of, cube.record, request.kind,
            SubjectRequest(request.of).title)

    def release(self, unused: float) -> None:
        """Release what was not looked at for a time (s)."""
        self._store.release(unused)

    async def _cut(
            self, cubes: Cubes, requests: Sequence[AnyView], gone: Gone
    ) -> _Cut:
        """Cut views from cubes, all at once."""
        async def one(place: int, request: AnyView) -> _View:
            masking = None
            if isinstance(request, (MomentsRequest, ProfilesRequest)) \
                    and request.mask_of is not None:
                masking = await self._evaluated(request.mask_of, gone)
            return await asyncio.to_thread(
                cut, cubes, request, masking, f'{place}/')

        found = await asyncio.gather(*(
            one(place, request) for place, request in enumerate(requests)))
        return (
            tuple(answer for answer, _ in found),
            {name: array for _, own in found for name, array in own.items()})

    async def _cubes(self, of: Source, gone: Gone) -> Cubes:
        """Return the cubes of something to look at."""
        if not isinstance(of, (DataFileSource, DatasetSource)):
            return await self._evaluated(of, gone)

        async def read(_: Gone) -> Cubes:
            return await asyncio.to_thread(of.read, self._workspace)

        return await self._store.get(of.model_dump_json(), read, gone)

    async def _evaluated(self, subject: Subject, gone: Gone) -> EvaluatedCubes:
        """Return the cubes of a subject, evaluated unless kept."""
        # Not by what it is called
        key = subject.model_dump_json(exclude={'title'})

        async def evaluate(gone: Gone) -> Cubes:
            return EvaluatedCubes(
                key, await self._renders.render(SubjectRequest(subject), gone))

        cubes = await self._store.get(key, evaluate, gone)
        assert isinstance(cubes, EvaluatedCubes)
        return cubes


def _fits_of(record: Any, kind: ArrayKind, title: str) -> bytes:
    """
    Return the FITS file of a value of an observation, whose card GBKFOF
    says what it is of.
    """
    with tempfile.TemporaryDirectory() as directory:
        filename = os.path.join(directory, 'cube.fits')
        gbkfit.outputs.write_fits(
            filename, record,
            cards=gbkfit.outputs.provenance_cards('view', kind)
            | dict(GBKFOF=title))
        with open(filename, 'rb') as file:
            return file.read()
