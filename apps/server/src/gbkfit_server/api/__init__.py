"""
The HTTP API of the server, written with FastAPI. The routes are thin:
gbkfit_server.server and the packages that it uses do the work. The
version of the API is in its path (/api/v1). The file openapi.json is
the contract of the API; python -m gbkfit_server.api prints it.
"""

from .app import *
