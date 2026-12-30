"""
The routes of the API, version 1, in a module for each subject. They are
thin: the server and its packages do the work.

The routes that read and write files are plain functions, which FastAPI
runs in threads because they block. The routes of runs, preparations,
renders and events are coroutines in the event loop.
"""

from fastapi import APIRouter

from . import (
    data,
    descriptions,
    evaluations,
    events,
    library,
    pieces,
    preparations,
    projects,
    recipes,
    renders,
    runs,
    server,
)


__all__ = [
    'router'
]


router = APIRouter()
# The contract groups the operations by the name of their module
for module in (
        server, library, projects, pieces, data, descriptions,
        evaluations, renders, runs, recipes, preparations, events):
    router.include_router(
        module.router, tags=[module.__name__.rpartition('.')[2]])
