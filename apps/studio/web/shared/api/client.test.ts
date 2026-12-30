import { afterEach, expect, test, vi } from 'vitest';
import { ANY, ApiError, call } from './client';

// Stub `fetch`, so that it gives this answer and records what it was called with
function answering(response: Response | Error) {
  const fetch = vi.fn<typeof globalThis.fetch>(async () => {
    if (response instanceof Error) throw response;
    return response;
  });
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

afterEach(() => vi.unstubAllGlobals());

test('a call names what is in its path and its query', async () => {
  const fetch = answering(Response.json({ cards: [] }));
  await call('get', '/data-headers/{file}', { path: { file: 'a/b c.fits' }, query: { array: 0 } });
  expect(fetch.mock.calls[0][0]).toBe('/api/v1/data-headers/a%2Fb%20c.fits?array=0');
});

test('what is not given is not in the query', async () => {
  const fetch = answering(Response.json({ cards: [] }));
  await call('get', '/data-headers/{file}', { path: { file: 'a' }, query: { array: undefined } });
  expect(fetch.mock.calls[0][0]).toBe('/api/v1/data-headers/a');
});

test('a change says the revision that it is based on, or that it is of any', async () => {
  const change = { path: { project: 'a' }, body: { text: 'b' } };
  for (const [basedOn, sent] of [
    ['1f', '"1f"'],
    [ANY, '*'],
  ]) {
    const fetch = answering(Response.json({ text: 'b', revision: '2' }));
    await call('put', '/notes/{project}', { ...change, basedOn });
    expect(new Headers(fetch.mock.calls[0][1]?.headers).get('If-Match')).toBe(sent);
  }
});

test('an answer without content is undefined', async () => {
  answering(new Response(null, { status: 204 }));
  expect(await call('delete', '/runs/{run_id}', { path: { run_id: 'a' } })).toBeUndefined();
});

// An answer with arrays, laid out as the server's arrays.py does it
function answerOf(header: object, values: Float32Array | Float64Array | Uint8Array): Response {
  const text = JSON.stringify(header);
  const said = new TextEncoder().encode(text.padEnd(Math.ceil((text.length + 4) / 8) * 8 - 4));
  const answer = new Uint8Array(4 + said.length + values.byteLength);
  new DataView(answer.buffer).setUint32(0, said.length, true);
  answer.set(said, 4);
  answer.set(new Uint8Array(values.buffer), 4 + said.length);
  return new Response(answer, { headers: { 'Content-Type': 'application/vnd.gbkfit.arrays' } });
}

test('the arrays of an answer are named, each where its header says', async () => {
  const said = { dtype: '<f4', arrays: [{ name: 'plane', shape: [1, 2], offset: 4 }] };
  answering(answerOf(said, new Float32Array([1, 2, 3])));
  const frame = await call('post', '/views', {
    body: {
      of: { kind: 'dataset', project: 'a', dataset: 'b' },
      views: [{ view: 'planes', kinds: ['data'], channel: 0 }],
    },
  });
  expect(frame.header).toEqual(said);
  expect(frame.arrays.get('plane')).toEqual(new Float32Array([2, 3]));
});

test('the arrays of an answer have the type that its header says', async () => {
  const doubles = { dtype: '<f8', arrays: [{ name: 'samples', shape: [2, 1], offset: 0 }] };
  answering(answerOf(doubles, new Float64Array([0.1, 1 / 3])));
  const posterior = await call('get', '/runs/{run_id}/posterior', { path: { run_id: 'a' } });
  expect(posterior.arrays.get('samples')).toEqual(new Float64Array([0.1, 1 / 3]));
  const bytes = { dtype: '|u1', arrays: [{ name: 'volume0', shape: [1, 1, 3], offset: 0 }] };
  answering(answerOf(bytes, new Uint8Array([0, 7, 255])));
  const light = await call('post', '/renders/galaxy-light', {
    body: { project: 'a', content: 'b', values: {}, size: 64, subpixels: 1 },
  });
  expect(light.arrays.get('volume0')).toEqual(new Uint8Array([0, 7, 255]));
});

test('an error of the server has its type and its message', async () => {
  const info = { type: 'in-use', title: 'In use', status: 409, detail: 'it runs', problems: [] };
  answering(
    new Response(JSON.stringify(info), {
      status: 409,
      headers: { 'Content-Type': 'application/problem+json' },
    }),
  );
  const error = await call('get', '/projects').catch((reason: unknown) => reason);
  expect(error).toBeInstanceOf(ApiError);
  expect(error).toMatchObject({ message: 'it runs', info });
});

test('an error of what stands before the server has its status', async () => {
  answering(new Response('<html>', { status: 502, statusText: 'Bad Gateway' }));
  await expect(call('get', '/projects')).rejects.toThrow('502 Bad Gateway');
});

test('no answer is said in words of the page', async () => {
  answering(new TypeError('Failed to fetch'));
  await expect(call('get', '/projects')).rejects.toThrow('Not connected to the server');
});
