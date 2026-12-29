"""
The routes of the API (version 1), by subject: thin, over the server and
its packages. Paths are relative to its workspace. The routes of the
files run in threads (they block); those of the runs, the preparations,
the renders and the events in the event loop.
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
# Each with the name of its subject, by which the contract groups them
for module in (
        server, library, projects, pieces, data, descriptions,
        evaluations, renders, runs, recipes, preparations, events):
    router.include_router(
        module.router, tags=[module.__name__.rpartition('.')[2]])
