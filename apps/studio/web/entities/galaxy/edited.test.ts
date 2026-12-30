import { expect, test } from 'vitest';
import type { Param } from '@/entities/parameter/param';
import { asList, getAt, setAt, type Options, type Path } from '@/shared/lib/options';
import { isInStep, withChange, withDescription, type EditedGalaxy } from './edited';
import { withoutPart } from './modelParts';
import { withoutTrait, withTrait } from './traits';

// A simple stand-in for the library's description of a galaxy. Each velocity trait has one
// parameter, and each component has a parameter with a value for each ring.
function describe(options: Options) {
  const radiiOf = ({ rnodes }: Options) => (rnodes as number[] | undefined) ?? null;
  const params = asList(options.components).flatMap((component, c) => [
    ...asList(component.vptraits).map((_, t) => ({
      name: `${String(component.name)}_v${t + 1}`,
      size: 1,
      owner: ['components', c, 'vptraits', t],
    })),
    {
      name: `${String(component.name)}_posa`,
      size: radiiOf(component)?.length ?? 1,
      radii: radiiOf(component),
      owner: ['components', c],
    },
  ]) as Param[];
  return { options, params };
}

const described = (galaxy: EditedGalaxy) => withDescription(galaxy, describe(galaxy.options));

const TRAITS = ['components', 0, 'vptraits'];
const PLACE = { traits: TRAITS, heights: null };
const GALAXY: EditedGalaxy = described({
  options: {
    components: [
      { name: 'a', rnodes: [0, 10], vptraits: [{ type: 'x' }, { type: 'y' }] },
      { name: 'b' },
    ],
  },
  properties: { a_v1: 1, a_v2: 2, a_posa: [0, 10], b_posa: 5 },
  described: null,
  moves: [],
});

test('a galaxy as its files have it takes its first description as it is', () => {
  expect(isInStep(GALAXY)).toBe(true);
  expect(GALAXY.properties).toEqual({ a_v1: 1, a_v2: 2, a_posa: [0, 10], b_posa: 5 });
});

test('a trait added and removed leaves nothing behind', () => {
  const more = described(
    withChange(GALAXY, { options: withTrait(GALAXY.options, PLACE, { type: 'z' }, null) }),
  );
  const valued = withChange(more, { properties: { ...more.properties, a_v3: 3 } });
  expect(isInStep(valued)).toBe(true);
  const back = described(withChange(valued, withoutTrait(valued.options, PLACE, 2)));
  expect(back.properties).toEqual(GALAXY.properties);
});

test('the values of the traits after one removed go with them', () => {
  const next = described(withChange(GALAXY, withoutTrait(GALAXY.options, PLACE, 0)));
  expect(next.properties).toEqual({ a_v1: 2, a_posa: [0, 10], b_posa: 5 });
});

test('several edits before a description are carried over in turn', () => {
  const once = withChange(GALAXY, withoutTrait(GALAXY.options, PLACE, 0));
  expect(isInStep(once)).toBe(false);
  expect(once.properties).toBe(GALAXY.properties);
  const twice = withChange(once, withoutPart(once.options, 'components', 1));
  expect(described(twice).properties).toEqual({ a_v1: 2, a_posa: [0, 10] });
  // The state after the first of the two edits is also right, because undo returns to it
  expect(described(once).properties).toEqual({ a_v1: 2, a_posa: [0, 10], b_posa: 5 });
});

test('values are resampled to other rings', () => {
  const path: Path = ['components', 0, 'rnodes'];
  const next = described(
    withChange(GALAXY, { options: setAt(GALAXY.options, path, [0, 5, 10, 15]) }),
  );
  expect(getAt(next.options, path)).toHaveLength(4);
  expect(next.properties.a_posa).toEqual([0, 5, 10, 10]);
});

test('a description of other options is let be, as is one had before', () => {
  const next = withChange(GALAXY, withoutTrait(GALAXY.options, PLACE, 0));
  expect(withDescription(next, describe(GALAXY.options))).toBe(next);
  expect(described(GALAXY)).toBe(GALAXY);
});
