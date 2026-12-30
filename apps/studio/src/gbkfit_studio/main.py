"""
The program gbkfit-studio. It starts gbkfit-server for a folder and
opens the Studio in the browser.

    gbkfit-studio [FOLDER] [the options of gbkfit-server]
"""

import os
import sys


def main() -> None:
    """Replace this process by gbkfit-server with the option --open."""
    command = [sys.executable, '-m', 'gbkfit_server', *sys.argv[1:], '--open']
    os.execv(sys.executable, command)
