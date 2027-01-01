"""The log of a worker that renders (see rendering.worker)."""

import logging

from gbkfit_server.rendering.worker import OncePerRender


def test_a_render_says_each_warning_once():
    once = OncePerRender()

    def said(*messages):
        """Return the messages that the filter lets through."""
        return [
            message for message in messages if once.filter(logging.LogRecord(
                'gbkfit', logging.WARNING, '', 0, message, (), None))]
    assert said('cut', 'cut', 'coarse', 'cut') == ['cut', 'coarse']
    once.start()
    assert said('cut') == ['cut']
