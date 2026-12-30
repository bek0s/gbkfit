"""
The pages that the server serves beside the API, e.g. the Studio. A
package declares a page with an entry point of the group
gbkfit_server.pages. The entry point has the name of the page, and
refers to a function that returns the folder of the built page.
"""

import logging
from importlib.metadata import entry_points


__all__ = [
    'installed_pages'
]


_log = logging.getLogger(__name__)


def installed_pages() -> dict[str, str]:
    """
    Return the folders of the installed pages, by the names of the
    pages. A page whose folder cannot be found is left out, with a
    warning in the log.
    """
    pages = {}
    for entry in sorted(
            entry_points(group='gbkfit_server.pages'), key=lambda e: e.name):
        try:
            pages[entry.name] = entry.load()()
        # The package of a page can raise any exception, and must not
        # stop the server
        except Exception as e:  # noqa: BLE001
            _log.warning(f"the page '{entry.name}' is not served: {e}")
    return pages
