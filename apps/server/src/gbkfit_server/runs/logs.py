"""
The logs of runs, which the tasks of the library write (see
gbkfit.tasks). A log can be read while it grows.
"""

import re

from gbkfit_server.model import Model


__all__ = [
    'Log',
    'LogLine',
    'read_log'
]


# The first line of a message: the time, the process and the thread, the
# level, the place in the code, and the text
_HEAD = re.compile(
    r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+:([^:]*:[^:]*):'
    r'(DEBUG|INFO|WARNING|ERROR|CRITICAL):([^:]*:[^:]*:\d+):(.*)')


class LogLine(Model):
    """A message of a log, which can have several lines."""
    time: str | None
    """
    The time on the clock of the machine that ran the fit, e.g.
    `2026-12-28 17:48:48`. The log does not tell the time zone. null if
    the text has no time, e.g. because it goes on with the last message
    of the answer before.
    """
    level: str
    """The level, e.g. 'warning'; empty if there is no time."""
    message: str
    source: str
    """
    The process and the place in the code that wrote the message; empty
    if there is no time.
    """


class Log(Model):
    """The messages of a log, or only those after a position."""
    lines: tuple[LogLine, ...]
    end: int
    """
    The position in the log after the last message. Send it as `after`
    to get only the messages after these.
    """


def read_log(filename: str, after: int, is_growing: bool) -> Log:
    """
    Read a log.

    Parameters
    ----------
    filename : str
        The file of the log.
    after : int
        The position to read from (see Log.end); 0 for the start.
    is_growing : bool
        Whether the run is still writing the log. An incomplete last
        line is then left for the next call.
    """
    with open(filename, 'rb') as file:
        file.seek(after)
        content = file.read()
    if is_growing:
        content = content[:content.rfind(b'\n') + 1]
    messages: list[list[str]] = []
    if content:
        text = content.decode(errors='replace').removesuffix('\n')
        for line in text.split('\n'):
            if not messages or _HEAD.fullmatch(line):
                messages.append([line])
            else:
                messages[-1].append(line)
    return Log(
        lines=tuple(_line_of('\n'.join(message)) for message in messages),
        end=after + len(content))


def _line_of(text: str) -> LogLine:
    """Return a message of a log from its text."""
    first, newline, rest = text.partition('\n')
    if (head := _HEAD.fullmatch(first)) is None:
        return LogLine(time=None, level='', message=text, source='')
    time, process, level, place, message = head.groups()
    return LogLine(
        time=time, level=level.lower(),
        message=message + newline + rest, source=f'{process} · {place}')
