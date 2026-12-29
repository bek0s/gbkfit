"""The server: what it does as long as it runs."""

import asyncio

from gbkfit_server.server import Server

from stand_ins import HeldExecutor
from waiting import until


def test_what_nothing_uses_is_released_after_an_error(root, monkeypatch):
    monkeypatch.setattr('gbkfit_server.server._LOOK', 0.01)
    looks = []

    def fail_once(unused):
        looks.append(unused)
        if len(looks) == 1:
            raise TypeError("a mistake of the code")

    async def run():
        server = Server(root, HeldExecutor())
        monkeypatch.setattr(server.views, 'release', fail_once)
        server.start()
        await until(lambda: len(looks) > 1)
        await server.close()

    asyncio.run(run())
