import { expect, test } from 'vitest';
import type { Path } from '@/entities/library/schema';
import {
  elementsOf,
  forRender,
  freeOption,
  keyName,
  lackingOf,
  limitedSpan,
  limitsOf,
  naturalSpan,
  propertyOf,
  resample,
  settingOf,
  SEVERAL,
  shortName,
  sliderReach,
  tieChoices,
  tiedValues,
  transition,
  validRange,
  withDefaults,
  withFreedom,
  withFreeOption,
  withPartsBefore,
  withValue,
  withValues,
  type Param,
} from './params';

const whole = { min: null, max: null, min_exclusive: false, max_exclusive: false };
const param = (name: string, owner: Path, size = 1, extra: Partial<Param> = {}): Param => ({
  name,
  title: null,
  desc: null,
  size,
  default: 1,
  unit: null,
  range: whole,
  period: null,
  owner,
  ...extra,
});

test('keys name their parameters', () => {
  expect(keyName('disk_posa')).toBe('disk_posa');
  expect(keyName('disk_posa[0:3]')).toBe('disk_posa');
});

test('a property is a setting of the values of its parameter', () => {
  const p = param('a', [], 3);
  expect(settingOf({}, p)).toEqual({ kind: 'fixed', values: [1] });
  expect(settingOf({ a: 2 }, p)).toEqual({ kind: 'fixed', values: [2] });
  expect(settingOf({ a: [1, 2, 3] }, p)).toEqual({ kind: 'fixed', values: [1, 2, 3] });
  expect(settingOf({ a: { value: 2, min: 0, max: 5 } }, p)).toEqual({
    kind: 'free',
    values: [2],
    held: 0,
  });
  expect(settingOf({ a: { min: 0, max: 5 } }, p)).toEqual({ kind: 'free', values: [], held: 0 });
  expect(settingOf({ a: { '*value': [1, 2, 3], min: 0, max: 5 } }, p)).toEqual({
    kind: 'free',
    values: [1, 2, 3],
    held: 0,
  });
  expect(settingOf({ a: [1, { value: 2, min: 0 }, 3] }, p)).toEqual({
    kind: 'free',
    values: [1, 2, 3],
    held: 2,
  });
  expect(settingOf({ a: [1, 'b', 3] }, p)).toEqual({ kind: 'other' });
  expect(settingOf({ a: 'b * 2' }, p)).toEqual({ kind: 'tied', expression: 'b * 2' });
  expect(settingOf({ 'a[0]': 2 }, p)).toEqual({ kind: 'other' });
  expect(settingOf({ a: { solve: 'b' } }, p)).toEqual({ kind: 'other' });
  expect(settingOf({ a: { solve: { type: 'gauss', mean: 1 } } }, p)).toEqual({
    kind: 'solved',
    solve: { type: 'gauss', mean: 1 },
  });
});

test('the parameters that no property sets have their defaults', () => {
  const params = [
    param('a', []),
    param('b', [], 3),
    param('c', []),
    param('d', [], 1, { default: null }),
  ];
  expect(withDefaults({ a: 0, 'b[0]': 2 }, params)).toEqual({ a: 0, 'b[0]': 2, c: 1 });
  expect(lackingOf({ a: 0, 'b[0]': 2 }, params)).toBe(1);
});

test('values are written in the form of their property', () => {
  const p = param('a', [], 3);
  expect(withValues(undefined, p, [2, 2, 2])).toBe(2);
  expect(withValues(undefined, p, [1, 2, 3])).toEqual([1, 2, 3]);
  expect(withValues({ value: 1, min: 0, max: 5 }, p, [1, 2, 3])).toEqual({
    '*value': [1, 2, 3],
    min: 0,
    max: 5,
  });
  expect(withValues({ '*value': [1, 2, 3], min: 0 }, p, [4, 4, 4])).toEqual({ value: 4, min: 0 });
  // (the limits of a free one kept, whatever its value)
  expect(withValues({ value: 120, min: 100, max: 160 }, param('b', []), [1])).toEqual({
    value: 1,
    min: 100,
    max: 160,
  });
});

test('the elements of a property, and the property of elements', () => {
  const p = param('a', [], 3);
  expect(elementsOf(undefined, p)).toEqual([1, 1, 1]);
  expect(elementsOf({ '*value': [1, 2, 3], min: 0 }, p)).toEqual([
    { value: 1, min: 0 },
    { value: 2, min: 0 },
    { value: 3, min: 0 },
  ]);
  expect(elementsOf([1, { value: 2 }, 3], p)).toEqual([1, { value: 2 }, 3]);
  expect(elementsOf('b', p)).toBeNull();
  expect(elementsOf({ solve: { type: 'gauss' } }, p)).toBeNull();
  // (in short: once what they share)
  expect(propertyOf([2, 2, 2])).toBe(2);
  expect(propertyOf([1, 2, 3])).toEqual([1, 2, 3]);
  expect(
    propertyOf([
      { value: 1, min: 0 },
      { value: 2, min: 0 },
    ]),
  ).toEqual({ '*value': [1, 2], min: 0 });
  expect(propertyOf([{ value: 1, min: 0 }, { value: 2 }])).toEqual([
    { value: 1, min: 0 },
    { value: 2 },
  ]);
  expect(propertyOf([1, { value: 2 }])).toEqual([1, { value: 2 }]);
  expect(withValue({ value: 1, min: 0 }, 5)).toEqual({ value: 5, min: 0 });
  expect(withValues([1, { value: 2, min: 0 }, 3], p, [4, 5, 6])).toEqual([
    4,
    { value: 5, min: 0 },
    6,
  ]);
});

test('a parameter is freed at its values, without limits of its own', () => {
  const [a, b] = [param('a', [], 3), param('b', [])];
  expect(withFreedom(2, b, true)).toEqual({ value: 2 });
  expect(withFreedom({ value: 2, min: 0 }, b, false)).toBe(2);
  expect(withFreedom(undefined, b, false)).toBe(1);
  expect(withFreedom([1, 2, 3], a, true)).toEqual({ '*value': [1, 2, 3] });
  expect(withFreedom({ '*value': [1, 2, 3], min: 0 }, a, false)).toEqual([1, 2, 3]);
  // (one element: freed, it takes what the free ones share)
  const some = [{ value: 1, min: 0, max: 5 }, { value: 2, min: 0, max: 6 }, 3];
  expect(withFreedom([1, 2, 3], a, true, 1)).toEqual([1, { value: 2 }, 3]);
  expect(withFreedom(some, a, true, 2)).toEqual([...some.slice(0, 2), { min: 0, value: 3 }]);
  expect(withFreedom({ '*value': [1, 2, 3], min: 0 }, a, false, 0)).toEqual([
    1,
    { value: 2, min: 0 },
    { value: 3, min: 0 },
  ]);
});

test('an option of free elements is one for all of them, or several', () => {
  const each = [
    { value: 1, min: 0 },
    { value: 2, min: 1 },
  ];
  expect(freeOption({ value: 1, min: 0 }, 'min')).toBe(0);
  expect(freeOption({ value: 1 }, 'min')).toBeUndefined();
  expect(freeOption(2, 'min')).toBeUndefined();
  expect(freeOption({ value: 1, '*min': [0, 1] }, 'min')).toBe(SEVERAL);
  expect(freeOption({ value: 1, '*min': [1, 1] }, 'min')).toBe(1);
  expect(freeOption(each, 'min')).toBe(SEVERAL);
  // (the fixed ones have none)
  expect(freeOption([3, { value: 1, min: 0 }], 'min')).toBe(0);
  expect(withFreeOption({ value: 1, '*min': [0, 1] }, 'min', 3)).toEqual({ value: 1, min: 3 });
  expect(withFreeOption({ value: 1, min: 0 }, 'min', undefined)).toEqual({ value: 1 });
  expect(withFreeOption(each, 'min', 0)).toEqual([
    { value: 1, min: 0 },
    { value: 2, min: 0 },
  ]);
});

test('the ranges of sliders stay within the valid ranges', () => {
  const right = { ...whole, min: 0, max: 90 };
  expect(validRange(param('a', [], 1, { range: right }))).toEqual([0, 90]);
  expect(validRange(param('a', []))).toEqual([-Infinity, Infinity]);
  const incl = sliderReach(param('incl', [], 1, { unit: 'deg', range: right }), 20);
  expect([incl.min, incl.max]).toEqual([0, 90]);
  // (also without a valid range; beyond it at a value there, see naturalSpan)
  const free = param('incl', [], 1, { unit: 'deg' });
  expect(naturalSpan(free, 45, 20)).toEqual([0, 90]);
  expect(naturalSpan(free, 120, 20)).toEqual([0, 240]);
  expect(naturalSpan(free, -30, 20)).toEqual([-60, 90]);
  // (a period's, as values are wrapped into it)
  const posa = sliderReach(param('posa', [], 1, { unit: 'deg', period: 360 }), 20);
  expect([posa.min, posa.max]).toEqual([0, 360]);
  const logm = sliderReach(param('mass_halo_log_m', [], 1, { default: 12 }), 20);
  expect([logm.min, logm.max]).toEqual([9, 15]);
  // (an end the range leaves out, a step in)
  const positive = { ...whole, min: 0, min_exclusive: true };
  const s = sliderReach(param('s', [], 1, { range: positive, default: 5 }), 20);
  expect([s.min, s.max, s.step]).toEqual([0.1, 20, 0.1]);
});

test('the span of a slider holds its value', () => {
  const v = param('v', [], 1, { unit: 'km / s', range: { ...whole, min: 0 } });
  expect(naturalSpan(v, 100, 20)).toEqual([0, 400]);
  expect(naturalSpan(v, 500, 20)).toEqual([0, 1000]);
});

test('the limits of a fit are those given, else those of the description', () => {
  const incl = param('incl', [], 1, { unit: 'deg', range: { ...whole, min: 0, max: 90 } });
  expect(limitsOf(incl, [null, null])).toEqual([0, 90]);
  expect(limitsOf(incl, [30, null])).toEqual([30, 90]);
  expect(limitsOf(param('a', []), [null, 5])).toEqual([null, 5]);
  // (the span of its slider, a bit wider, within the valid range)
  expect(limitedSpan(incl, 40, [30, 50], 20)).toEqual([26, 54]);
  expect(limitedSpan(incl, 40, [0, 90], 20)).toEqual([0, 90]);
  expect(limitedSpan(incl, 70, [30, 50], 20)).toEqual([26, 70]);
});

test('short names drop the prefixes of their owners', () => {
  const options = {
    components: [{ name: 'disk', vptraits: [{}, {}, { name: 'fast' }] }],
    mass: [{ name: 'halo' }],
  };
  const params = [
    param('disk_vpt2_rt', ['components', 0, 'vptraits', 1]),
    param('disk_vpt2_vt', ['components', 0, 'vptraits', 1]),
    param('disk_vpt_fast_vt', ['components', 0, 'vptraits', 2]),
    param('disk_posa', ['components', 0]),
    param('disk_nii6583_ratio', ['components', 0, 'lines', 1]),
    param('mass_halo_log_m', ['mass', 0]),
  ];
  expect(params.map((p) => shortName(p, options, params))).toEqual([
    'rt',
    'vt',
    'vt',
    'posa',
    'nii6583 ratio',
    'log_m',
  ]);
});

test('resampling by places, or evenly', () => {
  expect(resample([0, 10], 3)).toEqual([0, 5, 10]);
  expect(resample([0, 10, 20], 2)).toEqual([0, 20]);
  expect(resample([0, 10, 20], 3, [0, 1, 2], [0, 0.5, 4])).toEqual([0, 5, 20]);
});

test('the properties follow the parameters of the galaxy', () => {
  const vpt = (i: number): Path => ['components', 0, 'vptraits', i];
  const before = [
    param('d_vpt_vt', vpt(0)),
    param('d_vpt2_vt', vpt(1)),
    param('d_posa', ['components', 0], 3),
  ];
  const after = [param('d_vpt_vt', vpt(0)), param('d_posa', ['components', 0], 5)];
  const radii = { before: () => [0, 1, 2], after: () => [0, 0.5, 1, 1.5, 2] };
  const properties = {
    d_vpt_vt: 100,
    d_vpt2_vt: { value: 50, min: 0 },
    d_posa: [0, 10, 20],
    other: 3,
  };
  // (the first trait removed: the second is the first now)
  const moved = (owner: Path) =>
    owner.length === 4
      ? owner[3] === 0
        ? null
        : [...owner.slice(0, 3), (owner[3] as number) - 1]
      : owner;
  expect(transition(properties, before, after, moved, radii)).toEqual({
    d_vpt_vt: { value: 50, min: 0 },
    d_posa: [0, 5, 10, 15, 20],
    other: 3,
  });
  // (without a map: by name; the parameters gone, gone)
  expect(transition(properties, before, after, null, radii)).toEqual({
    d_vpt_vt: 100,
    d_posa: [0, 5, 10, 15, 20],
    other: 3,
  });
  // (to a scalar, the first)
  expect(
    transition(
      { d_posa: { '*value': [1, 2, 3], min: 0 } },
      before,
      [param('d_posa', ['components', 0])],
      null,
      radii,
    ),
  ).toEqual({
    d_posa: { value: 1, min: 0 },
  });
});

test('a render has the properties of the parameters alone', () => {
  const params = [param('a', [], 3), param('b', [])];
  expect(forRender({ a: [1, 2], b: 2, c: 3, 'a[0]': 1, 'b[0]': 1 }, params)).toEqual({
    a: [1, 1.5, 2],
    b: 2,
    'a[0]': 1,
  });
  // (the free ones at their values, whatever their limits)
  expect(
    forRender({ a: { '*value': [1, 2, 3], min: 5 }, b: { value: 2, min: 3 } }, params),
  ).toEqual({ a: [1, 2, 3], b: 2 });
  expect(forRender({ b: { min: 3 } }, params)).toEqual({});
});

test('the parameters of a part with an error stay, as they were', () => {
  const options = { components: [{ name: 'd' }, { name: 'b' }], mass: [{ name: 'h' }] };
  const before = [
    param('d_xpos', ['components', 0]),
    param('d_vpt_vt', ['components', 0, 'vptraits']),
    param('b_xpos', ['components', 1]),
    param('h_m', ['mass', 0]),
  ];
  // (the second is made, with another parameter)
  const made = [param('b_xpos', ['components', 1]), param('b_s', ['components', 1])];
  expect(withPartsBefore(before, made, null, options).map((p) => p.name)).toEqual([
    'd_xpos',
    'd_vpt_vt',
    'b_xpos',
    'b_s',
    'h_m',
  ]);
  // (the first was taken out since, and the other is in its place)
  const moved = (owner: Path) =>
    owner[0] !== 'components'
      ? owner
      : owner[1] === 0
        ? null
        : ['components', 0, ...owner.slice(2)];
  expect(
    withPartsBefore(before, [], moved, { components: [{ name: 'b' }] }).map((p) => p.name),
  ).toEqual(['b_xpos']);
});

test('a parameter is tied to the same one of other components', () => {
  const names = (list: { name: string }[]) => list.map((p) => p.name);
  const angle = (name: string, owner: Path, title: string, size = 1) =>
    param(name, owner, size, { title, unit: 'deg' });
  const posa = angle('gas_posa', ['components', 0], 'Position angle');
  const incl = angle('gas_incl', ['components', 0], 'Inclination');
  const other = angle('stars_posa', ['components', 1], 'Position angle');
  const rings = angle('dust_posa', ['components', 2], 'Position angle', 3);
  const params = [posa, incl, other, rings];
  expect(names(tieChoices(posa, params, {}))).toEqual(['stars_posa']);
  expect(names(tieChoices(rings, params, {}))).toEqual(['gas_posa', 'stars_posa']);
  expect(names(tieChoices(incl, params, {}))).toEqual([]);
  // (two traits of a component; one of another galaxy of a fit; without
  // titles, by the ends of their names)
  const speeds = [
    param('gas_vpt0_vt', ['galaxies', 0, 'components', 0, 'vptraits', 0]),
    param('gas_vpt1_vt', ['galaxies', 0, 'components', 0, 'vptraits', 1]),
    param('g2_gas_vpt0_vt', ['galaxies', 1, 'components', 0, 'vptraits', 0]),
  ];
  expect(names(tieChoices(speeds[0], speeds, {}))).toEqual(['g2_gas_vpt0_vt']);
});

test('a parameter is never tied in a circle, nor to one solved', () => {
  const names = (list: { name: string }[]) => list.map((p) => p.name);
  const [a, b, c, rings] = ['a', 'b', 'c', 'rings'].map((name, i) =>
    param(name, ['components', i], name === 'rings' ? 3 : 1, { title: 'Speed' }),
  );
  const params = [a, b, c, rings];
  expect(names(tieChoices(a, params, {}))).toEqual(['b', 'c']);
  // (c follows a through b, by an expression, or an element of a list)
  expect(names(tieChoices(a, params, { b: 'a', c: '2 * b' }))).toEqual([]);
  expect(names(tieChoices(a, params, { b: 'np.sin(a)' }))).toEqual(['c']);
  expect(names(tieChoices(a, params, { rings: [1, 'a', 2], b: 'rings[0]' }))).toEqual(['c']);
  expect(names(tieChoices(c, params, { b: 'a' }))).toEqual(['a', 'b']);
  expect(names(tieChoices(c, params, { b: { solve: { type: 'gauss' } } }))).toEqual(['a']);
});

test('a tie has the values of the other', () => {
  const params = [param('a', []), param('b', [], 3), param('c', []), param('d', [])];
  const properties = { a: 5, b: [1, 2, 3], c: 'b[1]', d: 'c' };
  expect(tiedValues('a', properties, params)).toEqual([5]);
  expect(tiedValues('b', properties, params)).toEqual([1, 2, 3]);
  expect(tiedValues(' b[2] ', properties, params)).toEqual([3]);
  expect(tiedValues('b[3]', properties, params)).toEqual([]);
  expect(tiedValues('d', properties, params)).toEqual([2]);
  expect(tiedValues('2 * a', properties, params)).toEqual([]);
  expect(tiedValues('c', { c: 'd', d: 'c' }, params)).toEqual([]);
});
