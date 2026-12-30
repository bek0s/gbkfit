"""
The contract of the API (openapi.json), from which clients are made.
"""

import json
import pathlib
import typing

from gbkfit_server.api import openapi
from gbkfit_server.errors import ErrorType


CONTRACT = pathlib.Path(__file__).parents[2] / 'openapi.json'


def test_the_contract_is_that_of_the_api():
    # This command writes the file: python -m gbkfit_server.api >
    # openapi.json
    assert json.loads(CONTRACT.read_text()) == openapi()


def test_an_operation_is_called_by_a_verb_and_is_of_a_subject():
    operations = [
        operation for path in openapi()['paths'].values()
        for operation in path.values()]
    names = [operation['operationId'] for operation in operations]
    assert len(set(names)) == len(names)
    assert {name.split('_')[0] for name in names} == {
        'check', 'compare', 'create', 'cut', 'delete', 'describe',
        'evaluate', 'export', 'follow', 'format', 'import', 'keep', 'list',
        'migrate', 'read', 'rename', 'render', 'resume', 'start', 'stop',
        'update', 'upload', 'write'}
    assert all(len(operation['tags']) == 1 for operation in operations)


def test_the_contract_says_what_each_body_is_as_openapi_does():
    # The body must be described by a schema. In OpenAPI 3.1 anything
    # beside the schema is ignored.
    contract = openapi()
    names = contract['components']['schemas']
    assert 'ServerEvent' in names
    for path, operations in contract['paths'].items():
        for operation in operations.values():
            for body in (operation.get('requestBody', {}),
                         *operation['responses'].values()):
                for content in body.get('content', {}).values():
                    assert set(content) == {'schema'}, path
                    assert content['schema'], path


def test_each_shape_says_what_it_is():
    schemas = openapi()['components']['schemas']
    assert [name for name, schema in schemas.items()
            if 'properties' in schema and not schema.get('description')] == []


def test_each_event_has_an_order_or_what_it_tells_has():
    schemas = openapi()['components']['schemas']

    def shape_of(schema):
        return schemas[schema['$ref'].rsplit('/', 1)[-1]]

    def is_ordered(shape):
        if 'oneOf' in shape:
            return all(is_ordered(shape_of(one)) for one in shape['oneOf'])
        return 'order' in shape['required']
    for event in schemas['ServerEvent']['oneOf']:
        shape = shape_of(event)
        assert is_ordered(shape) or any(
            is_ordered(shape_of(told)) for told in shape['properties'].values()
            if '$ref' in told), event


def test_what_is_sent_is_closed_and_an_answer_can_have_more():
    schemas = openapi()['components']['schemas']

    def is_closed(name):
        return schemas[name].get('additionalProperties') is False
    for name in ('StartRun', 'Reading', 'MomentsRequest', 'GalaxyAlone'):
        assert is_closed(name), name
    for name in ('Runs', 'ErrorInfo', 'Snapshot', 'Problem', 'Views'):
        assert not is_closed(name), name


def test_the_contract_says_how_the_token_is_given():
    contract = openapi()
    assert contract['security'] == [dict(header=[]), dict(query=[])]
    schemes = contract['components']['securitySchemes']
    assert schemes['header'] == dict(type='http', scheme='bearer')
    assert schemes['query']['name'] == 'token'


def test_the_contract_lists_the_types_of_errors():
    text = openapi()['info']['description']
    for type_ in typing.get_args(ErrorType.__value__):
        assert f'| `{type_}` | ' in text
