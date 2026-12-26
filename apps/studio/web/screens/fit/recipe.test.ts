import { expect, test } from 'vitest';
import { itemsOf, withItemName, withItems, withObservation, withoutItem } from './recipe';

const galaxy = (piece: string, name: string | null = null) => ({ name, piece, options: null });

test('a galaxy added has the layer of its values, saved or not', () => {
  const none = new Set<string>();
  const fit = withItems({ galaxies: [], observations: [] }, 'galaxies', [galaxy('ngc')], none);
  expect(fit.params).toEqual(['ngc']);
  expect(withObservation(fit, 'hi', none).params).toEqual(['ngc']);
  expect(withItemName(fit, 'galaxies', 0, 'disk', [], none).params).toEqual([{ of: 'disk', use: 'ngc' }]);
  expect(withItems(fit, 'galaxies', [galaxy('ugc')], none).params).toEqual(['ugc']);
  expect(withoutItem(fit, 'galaxies', 0, [], none).params).toEqual([]);
});

test('a fit that gives the values of a galaxy itself stays so until they are saved', () => {
  const own = { properties: { disk_incl: 30 } };
  const fit = { galaxies: ['ngc'], observations: ['hi'], params: [own] };
  expect(withItems(fit, 'observations', [], new Set()).params).toEqual([own]);
  expect(withItems(fit, 'galaxies', [...itemsOf(fit, 'galaxies'), galaxy('ugc', 'ugc')], new Set()).params).toEqual([{ of: 'ugc', use: 'ugc' }, own]);
  expect(withItems(fit, 'observations', [], new Set(['ngc'])).params).toEqual(['ngc', own]);
});
