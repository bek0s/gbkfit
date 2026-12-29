// The lines of the log of a run.
import { expect, test } from 'vitest';
import { logLines } from './log';

const head = (level: string) =>
  `2026-12-28 21:21:06,615:MainProcess(368):MainThread(124):${level}:gbkfit.setup._config:_load_sections:507:`;

test('a line has its time, its level and its message', () => {
  const [line] = logLines(`${head('WARNING')}observations[0]: the data (spectra) have no errors\n`);
  expect(line).toMatchObject({
    time: '21:21:06',
    level: 'warning',
    message: 'observations[0]: the data (spectra) have no errors',
  });
  expect(line.from).toContain('gbkfit.setup._config:_load_sections:507');
});

test('lines without a head go on with the message before them', () => {
  const lines = logLines(`${head('INFO')}result:\nchi2: 12\n  incl: 40\n${head('INFO')}done`);
  expect(lines.map(({ message }) => message)).toEqual(['result:\nchi2: 12\n  incl: 40', 'done']);
});

test('text that is no log is shown as it is', () => {
  expect(logLines('Traceback\n  File').map(({ message }) => message)).toEqual([
    'Traceback\n  File',
  ]);
  expect(logLines('')).toEqual([]);
});
