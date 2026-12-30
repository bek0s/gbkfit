"""Print the contract of the API (openapi.json)."""

import json

from gbkfit_server.api import openapi


print(json.dumps(openapi(), indent=2))
