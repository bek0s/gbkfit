import { expect, test } from 'vitest';
import { firstSentence, formsOf, memberOf, typesOf } from './schema';

test('the first sentence ends at a period before a capital or a bracket', () => {
  expect(firstSentence('A disk of rings. It is evaluated at every pixel.')).toBe('A disk of rings.');
  expect(firstSentence('A Gaussian (round). (Its sigma.)')).toBe('A Gaussian (round).');
  expect(firstSentence('One sentence only.')).toBe('One sentence only.');
  expect(firstSentence('No period at all')).toBe('No period at all');
});

test('the periods of abbreviations do not end the first sentence', () => {
  expect(firstSentence('The curve of Epinat et al. (2008). More.')).toBe('The curve of Epinat et al. (2008).');
  expect(firstSentence('Bins of pixels (e.g. Voronoi bins). More.')).toBe('Bins of pixels (e.g. Voronoi bins).');
  expect(firstSentence('A shape, i.e. A thing. More.')).toBe('A shape, i.e. A thing.');
});

test('a family that no option takes whole has the members of its definitions', () => {
  const member = (type: string, title: string) => ({ properties: { type: { const: type } }, title });
  const defs = { 'tracer.lines': member('lines', 'Emission lines'), 'tracer.losvd': member('losvd', 'Stellar velocities'), psf: { oneOf: [member('gauss', 'Gaussian')] } };
  expect(typesOf(defs, 'tracer').map((t) => t.label)).toEqual(['Emission lines', 'Stellar velocities']);
  expect(typesOf(defs, 'tracer', ['losvd']).map((t) => t.value)).toEqual(['losvd']);
  expect(memberOf(defs, 'tracer', 'losvd')?.title).toBe('Stellar velocities');
  expect(formsOf(defs, 'tracer', { type: 'lines' }).form?.title).toBe('Emission lines');
  expect(typesOf(defs, 'psf').map((t) => t.value)).toEqual(['gauss']);
  expect(typesOf(defs, 'lsf')).toEqual([]);
});
