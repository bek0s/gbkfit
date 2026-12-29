"""
The routes of the API (version 1), by subject: thin, over the server and
its packages. Paths are relative to its workspace. The routes of the
files run in threads (they block); those of the jobs, renders and events
in the event loop.
"""

from fastapi import APIRouter

from . import (
    catalogue,
    cubes,
    data,
    datasets,
    descriptions,
    drawings,
    events,
    jobs,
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
        server, projects, pieces, data, datasets, descriptions, catalogue,
        cubes, drawings, renders, runs, jobs, events):
    router.include_router(module.router)
