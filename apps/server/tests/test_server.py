"""The work that a running server does in the background."""

import asyncio

from gbkfit_server.limits import ServerLimits
from gbkfit_server.server import Server
from gbkfit_server.workspace.changes import ProjectChanged
from gbkfit_server.workspace.projects import write_notes
from gbkfit_server.workspace.revisions import ANY

from stand_ins import HeldExecutor
from waiting import until


def test_what_nothing_uses_is_released_after_an_error(root, monkeypatch):
    looks = []

    def fail_once(unused):
        looks.append(unused)
        if len(looks) == 1:
            raise TypeError("a mistake of the code")

    async def run():
        server = Server(root, HeldExecutor(), limits=ServerLimits(
            release_every_seconds=0.01))
        monkeypatch.setattr(server.evaluations, 'release', fail_once)
        async with server.running():
            await until(lambda: len(looks) > 1)

    asyncio.run(run())


def test_the_clients_hear_of_a_write_whichever_thread_did_it(
        root, monkeypatch):
    async def run():
        server, heard = Server(root, HeldExecutor()), []
        monkeypatch.setattr(
            server.events, 'publish', heard.append)
        async with server.running():
            await asyncio.to_thread(
                write_notes, server.workspace, 'study', 'notes', ANY)
            await until(lambda: heard)
        return heard[0], server.overviews.read('study').revision

    event, revision = asyncio.run(run())
    assert event == ProjectChanged(
        project='study', revision=revision, order=event.order)
