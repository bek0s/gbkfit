"""
The build of the package, which pyproject.toml describes: only with the
page of the Studio, which `npm run build` makes and git does not have.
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
        # An editable install finds the page whenever it is built
        if not self.editable_mode:
            _check_page()
        super().run()


class SdistWithPage(sdist):
    """Pack the sources and the page: no install needs Node.js."""

    def run(self) -> None:
        _check_page()
        super().run()


setuptools.setup(
    cmdclass={'build_py': BuildWithPage, 'sdist': SdistWithPage})
