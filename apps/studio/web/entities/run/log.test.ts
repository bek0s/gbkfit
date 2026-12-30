import { expect, test } from 'vitest';
import type { LogLine } from '@/shared/api/contract';
import { joined, timesOf } from './log';

const line = (message: string, time: string | null = '2026-12-28 21:21:06'): LogLine => ({
  time,
  level: time === null ? '' : 'info',
  message,
  source: '',
});

test('what is read of a log after its end goes on with it', () => {
  const before = { lines: [line('started'), line('result:')], end: 40 };
  const table = { lines: [line('chi2: 12', null), line('done')], end: 90 };
  expect(joined(before, table)).toEqual({
    lines: [line('started'), line('result:\nchi2: 12'), line('done')],
    end: 90,
  });
  expect(joined(before, { lines: [line('done')], end: 60 }).lines).toHaveLength(3);
  expect(joined(before, { lines: [], end: 40 })).toEqual(before);
  // A text that has no format of a log
  const text = { lines: [line('Traceback', null)], end: 9 };
  expect(joined({ lines: [], end: 0 }, text)).toEqual(text);
});

test('a line says its hour, and in full its day', () => {
  expect(timesOf(line('a'))).toEqual({ full: '2026-12-28 21:21:06', hour: '21:21:06' });
  expect(timesOf(line('a', null))).toEqual({ full: '', hour: '' });
});
