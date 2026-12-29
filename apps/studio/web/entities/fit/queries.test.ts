import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { expect, it, vi } from 'vitest';
import { call } from '@/shared/api/client';
import type { SetupCheck } from '@/shared/api/contract';
import { setupChecksQuery } from './queries';

vi.mock('@/shared/api/client', () => ({ call: vi.fn() }));

const check = (name: string, fit_problem: string | null): SetupCheck => ({
  name,
  problems: [],
  fit_problem,
});

it('the fits of a project are checked a few at a time, each shown as it is', async () => {
  const client = new QueryClient();
  const answers = [
    { checks: [check('a', 'no data')], nleft: 1 },
    { checks: [check('a', 'no data'), check('b', null)], nleft: 0 },
    // A piece changed: both are checked anew
    { checks: [check('a', null)], nleft: 1 },
    { checks: [check('a', null), check('b', null)], nleft: 0 },
  ];
  vi.mocked(call).mockImplementation((() => Promise.resolve(answers.shift())) as never);
  const shown: string[] = [];
  const query = setupChecksQuery('study');
  const stop = new QueryObserver(client, query).subscribe(({ data }) => {
    const now = data?.map(({ name, fit_problem }) => `${name}: ${fit_problem}`).join();
    if (now !== undefined && now !== shown.at(-1)) shown.push(now);
  });
  await vi.waitFor(() => expect(client.isFetching()).toBe(0));
  await client.invalidateQueries({ queryKey: query.queryKey });
  stop();
  expect(shown).toEqual(['a: no data', 'a: no data,b: null', 'a: null,b: null']);
});
