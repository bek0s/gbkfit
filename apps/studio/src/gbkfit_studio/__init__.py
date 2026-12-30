"""
The Studio of GBKFIT, a page that gbkfit-server serves. `npm run build`
builds the page from web/ into the folder page/ of this package. The
server finds the page by the entry point 'gbkfit_server.pages'.
"""

import os


__all__ = [
    'page'
]


def page() -> str:
    """
    Return the folder of the built page.

    Raises
    ------
    FileNotFoundError
        If the page is not built.
    """
    folder = os.path.join(os.path.dirname(__file__), 'page')
    if not os.path.isfile(os.path.join(folder, 'index.html')):
        raise FileNotFoundError(
            f"the page of the Studio is not built in {folder} (npm run build "
            f"in apps/studio)")
    return folder
