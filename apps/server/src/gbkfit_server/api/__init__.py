"""
The API of the server (FastAPI): thin routes over the server
(see gbkfit_server.server) and its packages, versioned (/api/v1), whose
contract is openapi.json (python -m gbkfit_server.api writes it).
"""

from .app import *
