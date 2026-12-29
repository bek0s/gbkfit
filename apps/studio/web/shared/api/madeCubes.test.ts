import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { expect, test, vi } from 'vitest';
import { ApiError } from './client';
import type { ErrorInfo } from './contract';
import { renewCubes } from './madeCubes';

const GONE: ErrorInfo = { type: 'gone', title: 'Gone', status: 410, detail: 'gone', problems: [] };

// An answer that gives the path of a cube, in use, and a view of that cube,
// which the server no longer keeps
async function askedAfter(ms: number): Promise<number> {
  vi.useFakeTimers();
  const client = new QueryClient();
  const stop = renewCubes(client);
  const make = vi.fn(async () => ({ arrays: [{ path: '@render/1' }] }));
  const unsubscribe = new QueryObserver(client, {
    queryKey: ['observed'],
    queryFn: make,
    staleTime: Infinity,
  }).subscribe(() => undefined);
  await vi.advanceTimersByTimeAsync(ms);
  await client
    .fetchQuery({
      queryKey: ['channel', '@render/1', 3],
      retry: false,
      queryFn: () => Promise.reject(new ApiError(GONE)),
    })
    .catch(() => undefined);
  await vi.advanceTimersByTimeAsync(10);
  stop();
  unsubscribe();
  client.clear();
  vi.useRealTimers();
  return make.mock.calls.length;
}

test('a cube released is made again as a view of it fails', async () => {
  expect(await askedAfter(600_000)).toBe(2);
});

test('a cube that had no room beside the others is not', async () => {
  expect(await askedAfter(1_000)).toBe(1);
});
