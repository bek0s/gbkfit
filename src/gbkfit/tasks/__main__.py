"""
Run a task of GBKFIT in a process of its own, for the programs that
start tasks (e.g. a server that runs jobs):

    python -m gbkfit.tasks [--lenient] [--verbose] [--result FILE] TASK
        [OPTIONS]

TASK is the name of a task function: eval, fit, resume, bootstrap, plot,
migrate, project_create, or one of prep_* (see gbkfit.tasks.prep).
OPTIONS are its arguments by name, as a JSON object; or -, to read them
from stdin (a command line has a limit of length). The log goes to
stderr (and to the run of the task). With --result, what the task
returns (e.g. the files that prep wrote) is written to FILE as JSON.
An error in a configuration or in the options, or of files and
folders, is reported without a traceback (with one if --verbose), with
exit status 1; an invalid command line exits with status 2.
"""

import argparse
import json
import logging
import sys
from typing import Any

from gbkfit.tasks import TASKS, exit_on_user_errors, log_to_console, run

# Not __name__, which is __main__, outside the logger 'gbkfit'
_log = logging.getLogger('gbkfit.tasks')


def _json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object (the options of a task; -: from stdin)."""
    try:
        value = json.loads(sys.stdin.read() if text == '-' else text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"invalid JSON: {e}")
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return value


def _make_parser() -> argparse.ArgumentParser:
    """Return the parser of the command line."""
    parser = argparse.ArgumentParser(
        prog='python -m gbkfit.tasks',
        description="Run a task of GBKFIT.")
    parser.add_argument(
        '--lenient', action='store_true',
        help="ignore unknown configuration options, sections and "
             "parameters with a warning, instead of failing")
    parser.add_argument(
        '--verbose', action='store_true', help="enable verbose logging")
    parser.add_argument(
        '--result', metavar='FILE',
        help="write what the task returns to FILE, as JSON")
    parser.add_argument(
        'task', choices=TASKS, metavar='TASK',
        help=f"the task: {', '.join(TASKS)}")
    parser.add_argument(
        'options', type=_json_object, nargs='?', default={},
        help="the arguments of the task by name, as a JSON object, or - to "
             "read them from stdin")
    return parser


def main() -> None:
    """
    Run a task: parse the command line, run the task with its options,
    and write what it returns, if asked.
    """
    parser = _make_parser()
    args = parser.parse_args()
    log_to_console(logging.DEBUG if args.verbose else logging.INFO)
    _log.debug(f"running task {args.task} with options {args.options}")
    with exit_on_user_errors(args.verbose):
        result = run(args.task, args.options, args.lenient)
        if args.result is not None:
            with open(args.result, 'w', encoding='utf-8') as f:
                json.dump(result, f)


if __name__ == '__main__':
    main()
