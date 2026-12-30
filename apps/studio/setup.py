"""
The build of the package. pyproject.toml describes the package. This
file adds the check that the page of the Studio is built, because the
page is not in git (`npm run build` makes it).
"""

import pathlib

import setuptools
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist
from setuptools.errors import FileError


_PAGE = pathlib.Path(__file__).parent / 'src/gbkfit_studio/page'


def _check_page() -> None:
    """Raise an error if the page is not built."""
    if not (_PAGE / 'index.html').is_file():
        raise FileError(
            "the page of the Studio is not built: run `npm ci` and "
            "`npm run build` in apps/studio first")


class BuildWithPage(build_py):
    """Copy the modules and the page into a wheel."""

    def run(self) -> None:
        # An editable install can be made before the page is built
        if not self.editable_mode:
            _check_page()
        super().run()


class SdistWithPage(sdist):
    """
    Pack the sources and the page. An install then needs no Node.js.
    """

    def run(self) -> None:
        _check_page()
        super().run()


setuptools.setup(
    cmdclass={'build_py': BuildWithPage, 'sdist': SdistWithPage})
