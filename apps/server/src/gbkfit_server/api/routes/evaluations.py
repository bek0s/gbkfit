"""
The routes of evaluations, and of views of evaluations and of data. The
work of a request is cancelled if its client closes the connection,
unless another request waits for the same work.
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
    """A response whose body is a FITS file."""
    media_type = 'application/fits'


@router.post(
    '/evaluations', response_class=ArraysResponse,
    responses=arrays_of(Evaluation))
async def evaluate(
        server: ServerDep, body: EvaluationRequest, gone: GoneDep
) -> Response:
    """
    Evaluate a galaxy, a setup or a run through an observation. The
    answer describes the evaluation, and has the views of the model and
    the data that the request asks for. The server keeps the evaluated
    model for a while, so that more views of it come quickly.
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
    Return one array of an evaluation as a FITS file. The header has the
    world coordinates, the unit, and the beam (`BMAJ`, `BMIN` and
    `BPA`). A Gaussian PSF counts as a beam. The header also tells what
    the array is.
    """
    return FitsResponse(await server.evaluations.fits(body, gone))


@router.post(
    '/views', response_class=ArraysResponse, responses=arrays_of(Views))
async def cut_views(
        server: ServerDep, body: ViewsRequest, gone: GoneDep) -> Response:
    """
    Return views of a model, of a file of data or of a dataset, in the
    order of the request. If one view cannot be made, its answer has the
    reason, and the other views are still made.
    """
    answer, arrays = await server.evaluations.views(body, gone)
    return ArraysResponse(
        await asyncio.to_thread(encode_arrays, answer, arrays))
