import { expect, test } from 'vitest';
import { KMS } from '@/shared/lib/units';
import { limitedSpan, limitsOf, naturalSpan, sliderReach, validRange } from './ranges';
import { param, whole } from './testParam';

test('the ranges of sliders stay within the valid ranges', () => {
  const right = { ...whole, min: 0, max: 90 };
  expect(validRange(param('a', [], 1, { valid_range: right }))).toEqual([0, 90]);
  expect(validRange(param('a', []))).toEqual([-Infinity, Infinity]);
  const incl = sliderReach(param('incl', [], 1, { unit: 'deg', valid_range: right }), 20);
  expect([incl.min, incl.max]).toEqual([0, 90]);
  // Without a valid range the span is the same. A value outside of the span makes it longer (see
  // naturalSpan).
  const free = param('incl', [], 1, { unit: 'deg' });
  expect(naturalSpan(free, 45, 20)).toEqual([0, 90]);
  expect(naturalSpan(free, 120, 20)).toEqual([0, 240]);
  expect(naturalSpan(free, -30, 20)).toEqual([-60, 90]);
  // The span of a parameter with a period is the period, because its values are wrapped into it
  const posa = sliderReach(param('posa', [], 1, { unit: 'deg', period: 360 }), 20);
  expect([posa.min, posa.max]).toEqual([0, 360]);
  const logm = sliderReach(param('mass_halo_log_m', [], 1, { default: 12 }), 20);
  expect([logm.min, logm.max]).toEqual([9, 15]);
  // A systemic velocity can be negative
  const vsys = sliderReach(param('disk_vsys', [], 1, { key: 'vsys', unit: KMS }), 20);
  expect([vsys.min, vsys.max]).toEqual([-500, 500]);
  // An exclusive end of the valid range is not on the slider. The slider starts one step after it.
  const positive = { ...whole, min: 0, is_min_exclusive: true };
  const s = sliderReach(param('s', [], 1, { valid_range: positive, default: 5 }), 20);
  expect([s.min, s.max, s.step]).toEqual([0.1, 20, 0.1]);
});

test('the span of a slider holds its value', () => {
  const v = param('v', [], 1, { unit: KMS, valid_range: { ...whole, min: 0 } });
  expect(naturalSpan(v, 100, 20)).toEqual([0, 400]);
  expect(naturalSpan(v, 500, 20)).toEqual([0, 1000]);
});

test('the limits of a fit are those given, else those of the description', () => {
  const incl = param('incl', [], 1, { unit: 'deg', valid_range: { ...whole, min: 0, max: 90 } });
  expect(limitsOf(incl, [null, null])).toEqual([0, 90]);
  expect(limitsOf(incl, [30, null])).toEqual([30, 90]);
  expect(limitsOf(param('a', []), [null, 5])).toEqual([null, 5]);
  // The slider is a little longer than the range between the limits, but stays in the valid range
  expect(limitedSpan(incl, 40, [30, 50], 20)).toEqual([26, 54]);
  expect(limitedSpan(incl, 40, [0, 90], 20)).toEqual([0, 90]);
  expect(limitedSpan(incl, 70, [30, 50], 20)).toEqual([26, 70]);
});
