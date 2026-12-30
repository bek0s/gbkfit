import { expect, test } from 'vitest';
import { seenOf, withoutSeen, withSeen, withSeenRenamed } from './seen';

const fit = {
  galaxies: ['west', 'east'],
  observations: ['co', 'hi'],
  seen: ['west', ['west.disk', 'east']],
};

test('an observation sees what is named for it, or everything', () => {
  expect(seenOf(fit, 0)).toEqual(['west']);
  expect(seenOf(fit, 1)).toEqual(['west.disk', 'east']);
  expect(seenOf(fit, 2)).toBeNull();
  expect(seenOf({ observations: ['co'] }, 0)).toBeNull();
});

test('a section that says nothing of any observation is left out', () => {
  const one = withSeen({ observations: ['co', 'hi'] }, 1, ['disk']);
  expect(one.seen).toEqual([null, ['disk']]);
  expect(withSeen(one, 1, [])).toEqual({ observations: ['co', 'hi'] });
});

test('a galaxy renamed is so before its components too', () => {
  expect(withSeenRenamed(fit, 'west', 'north').seen).toEqual([['north'], ['north.disk', 'east']]);
});

test('the only galaxy names its components once it has a name, and no longer without', () => {
  const alone = { observations: ['co', 'hi'], seen: [['disk'], null] };
  const named = withSeenRenamed(alone, null, 'west');
  expect(named.seen).toEqual([['west.disk'], null]);
  expect(withSeenRenamed(named, 'west', null).seen).toEqual([['disk'], null]);
});

test('an observation that saw only a galaxy that goes sees everything', () => {
  expect(withoutSeen(fit, 'west').seen).toEqual([null, ['east']]);
});
