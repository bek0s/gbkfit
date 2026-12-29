import { expect, test } from 'vitest';
import { pieceColour } from '../../components/ui/pieces';
import { coloursOf, partsOf } from './colours';

test('a part of the mass has the colour of the component it follows, or one of its own', () => {
  const { components, mass } = partsOf({
    components: [{ name: 'gas' }, {}],
    mass: [
      { name: 'halo' },
      { name: 'gas', component: 'gas' },
      { name: 'stars', surface: { component: 'component 2' } },
      { name: 'bulge' },
    ],
  });
  expect(components.map(({ name }) => name)).toEqual(['gas', 'component 2']);
  expect(mass.map(({ colour }) => colour)).toEqual([2, 0, 1, 3].map((i) => pieceColour(i)));
  expect(coloursOf(mass).get('bulge')).toBe(pieceColour(3));
  expect(partsOf({})).toEqual({ components: [], mass: [] });
});
