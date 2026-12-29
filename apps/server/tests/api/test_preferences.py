"""The routes of the preferences of the user."""

def test_the_preferences_of_the_user_are_set_and_read(client, user_home):
    info = client.get('/api/v1/preferences').json()
    assert info == dict(file=str(user_home / 'preferences.json'), values={})
    response = client.patch(
        '/api/v1/preferences', json={'theme': 'clay', 'colour-map': dict(
            map='viridis', inverted=False)})
    assert response.status_code == 200
    client.patch('/api/v1/preferences', json=dict(theme='amber'))
    assert client.get('/api/v1/preferences').json()['values'] == {
        'theme': 'amber', 'colour-map': dict(map='viridis', inverted=False)}
    assert client.patch(
        '/api/v1/preferences', json=['clay']).status_code == 422


def test_the_clients_are_told_of_preferences_set(
        server, client, monkeypatch):
    told = []
    monkeypatch.setattr(
        server.events, 'publish', lambda *event: told.append(event))
    preferences = client.patch(
        '/api/v1/preferences', json=dict(theme='clay')).json()
    assert told == [(
        'preferences', dict(type='preferences', preferences=preferences))]
