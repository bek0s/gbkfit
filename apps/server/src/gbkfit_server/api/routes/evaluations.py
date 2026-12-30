"""
The routes of evaluations, and of views of these and of data. They are
cancelled if the client goes away, unless another waits for the same.
"""

import asyncio

from fastapi import APIRouter, Response

from gbkfit_server.api.arrays import ArraysResponse, arrays_of
from gbkfit_server.api.contract import BINARY
from gbkfit_server.api.dependencies import GoneDep, ServerDep
from gbkfit_server.arrays import encode_arrays
from gbkfit_server.evaluation.evaluated import Evaluation
from gbkfit_server.evaluation.evaluations import (
    EvaluationRequest,
    FitsRequest,
    ViewsRequest,
)
from gbkfit_server.views.answers import Views


__all__ = [
    'router'
]


router = APIRouter()


class FitsResponse(Response):
    """An answer of a FITS file."""
    media_type = 'application/fits'


@router.post(
    '/evaluations', response_class=ArraysResponse,
    responses=arrays_of(Evaluation))
async def evaluate(
        server: ServerDep, body: EvaluationRequest, gone: GoneDep
) -> Response:
    """
    Evaluate a galaxy, a setup or a run through an observation, and
    return what is known of it, with views of it and of its data. A
    model evaluated is kept for a while: the next views of it are cut
    at once.
    """
    answer, arrays = await server.evaluations.evaluation(body, gone)
    return ArraysResponse(
        await asyncio.to_thread(encode_arrays, answer, arrays))


@router.post(
    '/evaluations/fits', response_class=FitsResponse,
    responses={200: {'content': {'application/fits': {'schema': BINARY}}}})
async def evaluate_as_fits(
        server: ServerDep, body: FitsRequest, gone: GoneDep) -> Response:
    """
    Return an array of an evaluation as a FITS file, with its world
    coordinates, its unit, its beam (`BMAJ`, `BMIN`, `BPA`: also a
    Gaussian PSF) and what it is of.
    """
    return FitsResponse(await server.evaluations.fits(body, gone))


@router.post(
    '/views', response_class=ArraysResponse, responses=arrays_of(Views))
async def cut_views(
        server: ServerDep, body: ViewsRequest, gone: GoneDep) -> Response:
    """
    Return views of a model, of a file of data or of a dataset, in the
    order asked for. One that cannot be made says why, and the others
    are made.
    """
    answer, arrays = await server.evaluations.views(body, gone)
    return ArraysResponse(
        await asyncio.to_thread(encode_arrays, answer, arrays))
