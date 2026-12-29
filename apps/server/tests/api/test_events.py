"""The stream of the events of the server."""

import asyncio
import json
import time

from gbkfit_server.api import create_app
from gbkfit_server.events import Events
from gbkfit_server.preferences import (
    Preferences,
    PreferencesChanged,
    PreferenceValues,
)


async def follow(app, token, told):
    """
    Follow the stream of an app until it ends, putting its events in a
    queue as they come.
    """
    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        for line in message.get('body', b'').splitlines():
            if line.startswith(b'data: '):
                told.put_nowait(json.loads(line.removeprefix(b'data: ')))

    await app(dict(
        type='http', method='GET', path='/api/v1/events',
        query_string=f'token={token}'.encode(), headers=[]), receive, send)


def test_a_stream_begins_with_all_that_its_events_change(
        server, token, root):
    async def main():
        told = asyncio.Queue()
        app = create_app(server, token, {'studio': root})
        following = asyncio.create_task(follow(app, token, told))
        first = await told.get()
        server.events.publish(PreferencesChanged(
            preferences=Preferences(
                file='', order=server.events.count(),
                values=PreferenceValues(theme='clay'))))
        second = await told.get()
        server.events.close()
        await following
        return first, second

    first, second = asyncio.run(main())
    assert first['type'] == 'snapshot'
    assert first['server']['workspace'] == dict(
        folder=root, name=root.rsplit('/', 1)[-1], is_project=False)
    assert first['server']['pages'] == ['studio']
    assert first['renders'] == []
    assert first['preferences']['values'] == dict(pictures=None)
    assert second == dict(type='preferences', preferences=dict(
        file='', order=first['order'] + 1,
        values=dict(pictures=None, theme='clay')))


def test_preferences_that_cannot_be_read_leave_the_stream(
        server, token, user_home):
    user_home.mkdir()
    (user_home / 'preferences.json').write_text('{')
    assert server.snapshot(()).preferences is None


def test_the_order_goes_on_as_the_server_starts_anew():
    before = Events()
    orders = [before.count() for _ in range(3)]
    assert orders == sorted(set(orders))
    time.sleep(0.01)
    assert Events().count() > orders[-1]
