import { expect, test } from 'vitest';
import { retyped } from './newItems';
import { firstSentence, formsOf, memberOf, typesOf } from './schema';

test('the first sentence ends at a period before a capital or a bracket', () => {
  expect(firstSentence('A disk of rings. It is evaluated at every pixel.')).toBe('A disk of rings');
  expect(firstSentence('A Gaussian (round). (Its sigma.)')).toBe('A Gaussian (round)');
  expect(firstSentence('One sentence only.')).toBe('One sentence only');
  expect(firstSentence('No period at all')).toBe('No period at all');
});

test('the periods of abbreviations do not end the first sentence', () => {
  expect(firstSentence('The curve of Epinat et al. (2008). More.')).toBe(
    'The curve of Epinat et al. (2008)',
  );
  expect(firstSentence('Bins of pixels (e.g. Voronoi bins). More.')).toBe(
    'Bins of pixels (e.g. Voronoi bins)',
  );
  expect(firstSentence('A shape, i.e. A thing. More.')).toBe('A shape, i.e. A thing');
});

test('a family that no option takes whole has the members of its definitions', () => {
  const member = (type: string, title: string) => ({
    properties: { type: { const: type } },
    title,
  });
  const defs = {
    'tracer.lines': member('lines', 'Emission lines'),
    'tracer.losvd': member('losvd', 'Stellar velocities'),
    psf: { oneOf: [member('gauss', 'Gaussian')] },
  };
  expect(typesOf(defs, 'tracer').map((t) => t.label)).toEqual([
    'Emission lines',
    'Stellar velocities',
  ]);
  expect(typesOf(defs, 'tracer', ['losvd']).map((t) => t.value)).toEqual(['losvd']);
  expect(memberOf(defs, 'tracer', 'losvd')?.title).toBe('Stellar velocities');
  expect(formsOf(defs, 'tracer', { type: 'lines' }).form?.title).toBe('Emission lines');
  expect(typesOf(defs, 'psf').map((t) => t.value)).toEqual(['gauss']);
  expect(typesOf(defs, 'lsf')).toEqual([]);
});

test('an item given another type is of one of its forms', () => {
  const form = (type: string, required: string[], optional: string[], example?: object) => ({
    properties: Object.fromEntries([
      ['type', { const: type }],
      ...[...required, ...optional].map((key) => [key, {}]),
    ]),
    required: ['type', ...required],
    examples: example ? [example] : undefined,
  });
  const start = { type: 'moffat', fwhm: 1, beta: 3 };
  const defs = {
    psf: {
      oneOf: [
        form('gauss', ['sigma'], ['ratio']),
        form('ggauss', ['alpha', 'beta'], ['ratio']),
        form('moffat', ['alpha', 'beta'], ['ratio'], start),
        form('moffat', ['fwhm', 'beta'], ['ratio']),
      ],
    },
  };
  // The form follows from the options that the item has, or else from the library's example
  expect(retyped(defs, 'psf', { type: 'gauss', sigma: 2, ratio: 0.9 }, 'moffat')).toEqual({
    type: 'moffat',
    fwhm: 1,
    beta: 3,
    ratio: 0.9,
  });
  expect(retyped(defs, 'psf', { type: 'ggauss', alpha: 2, beta: 4 }, 'moffat')).toEqual({
    type: 'moffat',
    alpha: 2,
    beta: 4,
  });
  expect(retyped(defs, 'psf', { type: 'moffat', alpha: 2, beta: 4 }, 'moffat')).toEqual({
    type: 'moffat',
    alpha: 2,
    beta: 4,
  });
});
