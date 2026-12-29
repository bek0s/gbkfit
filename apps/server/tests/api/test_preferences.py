"""The routes of the preferences of the user."""

def test_the_preferences_of_the_user_are_set_and_read(client, user_home):
    info = client.get('/api/v1/preferences').json()
    assert info == dict(
        file=str(user_home / 'preferences.json'), order=info['order'],
        values=dict(pictures=None))
    response = client.patch(
        '/api/v1/preferences', json={'theme': 'clay', 'colour-map': dict(
            map='viridis', inverted=False)})
    assert response.status_code == 200
    client.patch('/api/v1/preferences', json=dict(theme='amber'))
    assert client.get('/api/v1/preferences').json()['values'] == {
        'pictures': None, 'theme': 'amber',
        'colour-map': dict(map='viridis', inverted=False)}
    assert client.patch(
        '/api/v1/preferences', json=['clay']).status_code == 422


def test_a_device_of_the_pictures_that_is_none_is_refused(client):
    for driver, path in (
            (dict(type='gpu'), ['pictures']),
            (dict(type='cuda', device='first'), ['pictures', 'device']),
            (dict(type='cuda', device=99), ['pictures', 'device'])):
        refused = client.patch(
            '/api/v1/preferences', json=dict(pictures=driver))
        assert refused.status_code == 422
        assert refused.json()['problems'][0]['path'] == path


def test_the_clients_are_told_of_preferences_set(
        server, client, monkeypatch):
    told = []
    monkeypatch.setattr(
        server.events, 'publish',
        lambda event: told.append(event.model_dump()))
    before = client.get('/api/v1/preferences').json()
    preferences = client.patch(
        '/api/v1/preferences', json=dict(theme='clay')).json()
    assert told == [dict(type='preferences', preferences=preferences)]
    assert preferences['order'] > before['order']
    assert client.get('/api/v1/preferences').json() == preferences
