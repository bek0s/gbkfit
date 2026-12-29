"""
The routes of the API (version 1), by subject: thin, over the server and
its packages. Paths are relative to its workspace. The routes of the
files run in threads (they block); those of the jobs, renders and events
in the event loop.
"""

from fastapi import APIRouter

from . import (
    cubes,
    data,
    datasets,
    descriptions,
    drawings,
    events,
    jobs,
    library,
    pieces,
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
        cubes, drawings, renders, runs, jobs, events):
    router.include_router(module.router)
