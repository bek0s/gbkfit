import { expect, test } from 'vitest';
import { mapRangeOf, partsWhereLit, type MapKind } from './mapKinds';
import type { BoardModel } from './models';

const drawn = (...values: number[]) => ({ values: Float32Array.from(values) });
const kind = (key: string, maps: MapKind['maps']) => ({ key, maps }) as MapKind;
const model = (systemic: number | null, part?: boolean) =>
  ({
    evaluated: { placement: systemic === null ? null : { systemic_velocity: systemic } },
    part,
  }) as BoardModel;

const [WHOLE, PART] = [model(1000), model(1000, true)];
const LIGHT = kind('moment0', {
  models: [{ model: drawn(10, 10, 10) }, { model: drawn(5, 0.01, 0) }],
});
const VELOCITY = kind('moment1', {
  models: [
    { model: drawn(900, 1000, 1100), residual: drawn(1, 2, 3) },
    { model: drawn(910, 990, 1090) },
  ],
});

test('the velocities of a part are blank where it has next to none of the light', () => {
  const [light, velocity] = partsWhereLit([WHOLE, PART], [LIGHT, VELOCITY]);
  expect(light).toBe(LIGHT);
  expect(velocity.maps.models[0]).toBe(VELOCITY.maps.models[0]);
  expect([...velocity.maps.models[1].model!.values]).toEqual([910, NaN, NaN]);
});

test('the blanked values are the same array each time', () => {
  const valuesNow = () =>
    partsWhereLit([WHOLE, PART], [LIGHT, VELOCITY])[1].maps.models[1].model!.values;
  expect(valuesNow()).toBe(valuesNow());
});

test('nothing is blanked without a part, or while the light is not read', () => {
  const kinds = [LIGHT, VELOCITY];
  expect(partsWhereLit([WHOLE, WHOLE], kinds)).toBe(kinds);
  expect(partsWhereLit([WHOLE, PART], [VELOCITY])).toEqual([VELOCITY]);
});

test('the colours of velocities are centred on the systemic velocity of the part shown', () => {
  const [low, high] = mapRangeOf(VELOCITY, [WHOLE, model(1020, true)])!;
  expect((low + high) / 2).toBeCloseTo(1020);
  expect(low).toBeLessThan(910);
});

test('the colours are those of the data, or, without data, those of the first model', () => {
  const maps = { data: drawn(0, 50, 100), models: [{ model: drawn(0, 1, 2) }] };
  expect(mapRangeOf(kind('moment0', maps), [WHOLE])![1]).toBe(100);
  expect(mapRangeOf(kind('moment0', { models: maps.models }), [WHOLE])![1]).toBe(2);
  expect(mapRangeOf(kind('moment0', { models: [{}] }), [WHOLE])).toBeNull();
});
