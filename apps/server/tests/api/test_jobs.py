"""The routes of the jobs."""

from waiting import job_ended


def test_a_job_writes_a_run(client, setup):
    response = client.post('/api/v1/jobs', json=dict(task='eval', options=dict(
        mode='model', config=setup, profile_iters=0)))
    assert response.status_code == 201
    job = job_ended(client, response.json())
    assert job['state'] == 'complete', job['output']
    run = client.get(f"/api/v1/runs/{job['run']}").json()
    assert 'model' in {product['kind'] for product in run['products']}
    assert client.get('/api/v1/runs/study/nothing').status_code == 404
