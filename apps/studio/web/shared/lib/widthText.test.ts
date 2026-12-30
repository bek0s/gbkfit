import { expect, test } from 'vitest';
import { beamText, channelsText, widthsText } from './widthText';

test('two widths are said as one if they are the same within 1 %', () => {
  expect(widthsText(3, 2)).toBe('3″ × 2″');
  expect(widthsText(3, 2.98)).toBe('3″');
  expect(widthsText(0.2, 0.2)).toBe('0.2″');
});

test('a beam has the angle of its major axis, unless it is round', () => {
  expect(beamText({ major: 13.24, minor: 10, angle: -20.04 })).toBe('13.2″ × 10″ at −20°');
  expect(beamText({ major: 5, minor: 5, angle: 30 })).toBe('5″');
});

test('channels have their width, whichever way their velocities go', () => {
  expect(channelsText(40, -5.0004)).toBe('40 × 5 km/s');
  expect(channelsText(40, undefined)).toBe('40');
});
