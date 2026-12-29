"""
The routes of the API (version 1), by subject: thin, over the server and
its packages. Paths are relative to its workspace. The routes of the
files run in threads (they block); those of the runs, the preparations,
the renders and the events in the event loop.
"""

from fastapi import APIRouter

from . import (
    cubes,
    data,
    datasets,
    descriptions,
    drawings,
    events,
    library,
    pieces,
    preparations,
    projects,
    renders,
    runs,
    server,
)


__all__ = [
    'router'
]


router = APIRouter()
for module in (
        server, library, projects, pieces, data, datasets, descriptions,
        cubes, drawings, renders, runs, preparations, events):
    router.include_router(module.router)
