import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { expect, it, vi } from 'vitest';
import { checksQuery, type CheckedFolder } from './checks';

interface Check {
  name: string;
  found: string;
}

const check = (name: string, found: string): Check => ({ name, found });

it('the pieces of a project are checked a few at a time, each shown as it is', async () => {
  const client = new QueryClient();
  const answers = [
    { checks: [check('a', 'wrong')], nleft: 1 },
    { checks: [check('a', 'wrong'), check('b', 'right')], nleft: 0 },
    // A piece has changed, so both are checked again
    { checks: [check('a', 'right')], nleft: 1 },
    { checks: [check('a', 'right'), check('b', 'right')], nleft: 0 },
  ];
  const ask = () => Promise.resolve(answers.shift()!);
  const shown: string[] = [];
  const query = checksQuery(
    { folder: 'setups', nameOf: ({ name }) => name, ask, onScreen: new Set() },
    'study',
  );
  const stop = new QueryObserver(client, query).subscribe(({ data }) => {
    const now = data?.map(({ name, found }) => `${name}: ${found}`).join();
    if (now !== undefined && now !== shown.at(-1)) shown.push(now);
  });
  await vi.waitFor(() => expect(client.isFetching()).toBe(0));
  await client.invalidateQueries({ queryKey: query.queryKey });
  stop();
  expect(shown).toEqual(['a: wrong', 'a: wrong,b: right', 'a: right,b: right']);
});

it('those on the screen are asked for first, as they are when it is asked', async () => {
  const onScreen = new Set(['c']);
  const asked: string[][] = [];
  const ask: CheckedFolder<Check>['ask'] = ({ first }) => {
    asked.push(first);
    onScreen.clear();
    onScreen.add('b');
    return Promise.resolve({ checks: [], nleft: 2 - asked.length });
  };
  await new QueryClient().fetchQuery(
    checksQuery({ folder: 'setups', nameOf: ({ name }) => name, ask, onScreen }, 'study'),
  );
  expect(asked).toEqual([['c'], ['b']]);
});
