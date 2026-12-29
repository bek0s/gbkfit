import { expect, test } from 'vitest';
import { otherKeys, samplingKeys } from './sections';

test('an option that no section has is not taken for one of the sampling', () => {
  const options = ['type', 'size', 'slit_pa', 'rota', 'tracer', 'unit', 'dtype', 'newest'];
  const member = { properties: Object.fromEntries(options.map((key) => [key, {}])) };
  expect(samplingKeys(member)).toEqual(['size', 'slit_pa', 'rota']);
  expect(otherKeys(member)).toEqual(['newest']);
});
