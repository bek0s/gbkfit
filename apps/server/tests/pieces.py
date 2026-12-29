"""
The pieces of a project (by default, that of the fixtures) by the routes
of the API: each function returns the response.
"""

from urllib.parse import quote


def _ask(client, method, folder, name, project, *, based_on=None, **given):
    """Ask for a piece, or change one based on a revision ('*': any)."""
    headers = {} if based_on is None else {
        'if-match': based_on if based_on == '*' else f'"{based_on}"'}
    return client.request(
        method, f'/api/v1/pieces/{folder}/{quote(name, safe="")}',
        params=dict(project=project) | given.pop('params', {}),
        headers=headers, **given)


def read(client, folder, name, project='study'):
    return _ask(client, 'get', folder, name, project)


def create(client, folder, name, content=None, values=None, project='study'):
    """Create a piece of its content, or the template of its folder."""
    given = dict(kind='template') if content is None \
        else dict(kind='content', content=content, values=values)
    return client.post('/api/v1/pieces', json=dict(
        project=project, folder=folder, name=name, **given))


def copy(client, folder, source, project='study'):
    return client.post('/api/v1/pieces', json=dict(
        kind='copy', project=project, folder=folder, source=source))


def write(
        client, folder, name, content, values=None, based_on='*',
        project='study'):
    return _ask(
        client, 'put', folder, name, project, based_on=based_on,
        json=dict(content=content, values=values))


def rename(client, folder, name, to, based_on='*', project='study'):
    return _ask(
        client, 'patch', folder, name, project, based_on=based_on,
        json=dict(name=to))


def delete(
        client, folder, name, with_runs=False, based_on='*',
        project='study'):
    return _ask(
        client, 'delete', folder, name, project, based_on=based_on,
        params=dict(with_runs=with_runs))
