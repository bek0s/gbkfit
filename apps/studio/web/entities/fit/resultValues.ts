// The values of the results of fits as rows (see result.ts): of one
// result, each element of its parameters, with what the library says of it
// (its title; the radius of the ring it is of), its errors, its range and
// what set it; of several, side by side, each row the same quantity in
// all of them.
import { componentsOf, ringRadii } from '@/entities/galaxy/components';
import type { MassScale } from '@/entities/galaxy/massScales';
import { isObject } from '@/entities/library/schema';
import { keyName } from '@/entities/parameter/params';
import { usePieces } from '@/entities/piece/queries';
import { useSetupDescriptions } from '@/shared/api/queries';
import { significant } from '@/shared/lib/format';
import { groupsOf } from './groups';
import { itemsOf, type Options } from './recipe';
import { estimateOf, limitOf, propertyOf, unitOf, type Estimate, type FitResult } from './result';

export interface ResultValue extends Estimate {
  // Its element (e.g. 'disk_vpt_vt[3]') and its parameter ('disk_vpt_vt')
  element: string;
  param: string;
  title: string | null;
  // The radius (arcsec) of the ring it is of (null: of none)
  radius: number | null;
  unit: string | null;
  // What its value repeats after (e.g. 360 of an angle; null: never)
  period: number | null;
  // The limits of the range it was fitted in (null: none), and that of
  // them that it ended at
  min: number | null;
  max: number | null;
  limit: 'min' | 'max' | null;
  // What set it: the fit, its start (fixed), others (an expression of
  // them), or the data, solved; or of a value worked out of others, e.g. a
  // scale of a halo, the parameters (derived)
  state: 'free' | 'fixed' | 'tied' | 'solved' | 'derived';
}

// What the library says of a parameter of a result, by its name
export interface ParamFacts {
  title: string | null;
  // What makes it, e.g. a component of a galaxy (see groupsOf)
  group: string | null;
  radii: number[] | null;
}

// The values of the best fit of a result, in the order of the library, and
// those worked out of them, if its recipe has any (derived)
export function valuesOf(result: FitResult, facts: Map<string, ParamFacts>): ResultValue[] {
  const best = result.solutions[0];
  if (!best) return [];
  const properties = result.params.properties ?? {};
  const derived = Object.keys(best.derived ?? {}).map((element): ResultValue => ({
    element,
    param: keyName(element),
    title: null,
    radius: null,
    unit: unitOf(result.units, element) ?? null,
    period: null,
    ...estimateOf(result, element),
    min: null,
    max: null,
    limit: null,
    state: 'derived',
  }));
  const ofParams = Object.entries(best.elements).map(([element, value]): ResultValue => {
    const param = keyName(element);
    const { title = null, radii = null } = facts.get(param) ?? {};
    const free = element in best.free;
    const property = propertyOf(properties, element);
    return {
      element,
      param,
      title,
      radius: radii?.[indexOf(element)] ?? null,
      unit: unitOf(result.units, element) ?? null,
      period: result.periods?.[element] ?? null,
      ...(free ? estimateOf(result, element) : { value, below: null, above: null }),
      min: free ? limitIn(property, 'min') : null,
      max: free ? limitIn(property, 'max') : null,
      limit: free ? limitOf(result, element) : null,
      state: free
        ? 'free'
        : typeof property === 'string'
          ? 'tied'
          : isObject(property) && 'solve' in property
            ? 'solved'
            : 'fixed',
    };
  });
  return [...ofParams, ...derived];
}

// The values of the free parameters of a run so far (by its elements), of
// the parameters of its recipe
export function valuesSoFar(
  best: Record<string, number>,
  params: { name: string; unit: string | null; properties: Options }[],
  facts: Map<string, ParamFacts>,
): ResultValue[] {
  return Object.entries(best).map(([element, value]) => {
    const name = keyName(element);
    const param = params.find((each) => each.name === name);
    const property = propertyOf(param?.properties ?? {}, element);
    const { title = null, radii = null } = facts.get(name) ?? {};
    return {
      element,
      param: name,
      title,
      radius: radii?.[indexOf(element)] ?? null,
      unit: param?.unit ?? null,
      period: null,
      value,
      below: null,
      above: null,
      min: limitIn(property, 'min'),
      max: limitIn(property, 'max'),
      limit: null,
      state: 'free',
    };
  });
}

// A free value of a result as a plot names it: by its title, with the ring
// it is of, if any, and what makes it, if others have the same title
export type NamedValue = ResultValue & { label: string };

export function freeValues(
  values: ResultValue[],
  groups: { title: string; params: { name: string }[] }[],
): NamedValue[] {
  const free = values.filter(({ state }) => state === 'free');
  const named = free.map(
    ({ element, title, radius }) =>
      `${title ?? element}${radius === null ? '' : ` at ${significant(radius, 4)}″`}`,
  );
  return free.map((value, i) => {
    const isAlone = named.filter((name) => name === named[i]).length === 1;
    const group = groups.find(({ params }) => params.some(({ name }) => name === value.param));
    return { ...value, label: isAlone || !group ? named[i] : `${named[i]}, ${group.title}` };
  });
}

// Whether two values differ by more than their errors, those towards each
// other (without errors: not known, so no); of angles, the short way round
export function apart(a: ResultValue, b: ResultValue): boolean {
  const turns = a.period === null ? 0 : Math.round((a.value - b.value) / a.period) * a.period;
  const away = b.value + turns - a.value;
  const [towardsB, towardsA] = away > 0 ? [a.above, b.below] : [a.below, b.above];
  return towardsA !== null && towardsB !== null && Math.abs(away) > Math.hypot(towardsA, towardsB);
}

// The scales of a component of the mass of a result as values of it, named
// as the derived values of a fit call them, after their galaxy (e.g.
// 'west.dark'), if the component is given by one
export function massValuesOf({
  label,
  scales,
}: {
  label: string;
  scales: MassScale[];
}): ResultValue[] {
  return scales.flatMap(({ component, name, unit, value, within, below, above }) => {
    const element = `${label.slice(0, -component.length)}${name}`;
    return value === null
      ? []
      : [
          {
            element,
            param: element,
            title: null,
            radius: within,
            unit,
            period: null,
            value,
            below,
            above,
            min: null,
            max: null,
            limit: null,
            state: 'derived' as const,
          },
        ];
  });
}

// A limit of the range of a property of a free parameter (null: none)
function limitIn(property: unknown, limit: 'min' | 'max'): number | null {
  const value = isObject(property) ? property[limit] : null;
  return typeof value === 'number' ? value : null;
}

// The index of an element of a parameter ('disk_vpt_vt[3]': 3; of one of
// a single value: 0)
function indexOf(element: string): number {
  return Number(/\[(\d+)\]$/.exec(element)?.[1] ?? 0);
}

// A quantity of several results: a parameter, or one element of it, in one
// unit; of rings, that at a radius, whichever ring of each result that is
export interface ComparedValue {
  key: string;
  // Its name (of rings, that of the parameter)
  name: string;
  title: string | null;
  radius: number | null;
  unit: string | null;
  // (null: a result has no such value)
  values: (ResultValue | null)[];
}

// The values of several results side by side, those of the rings of a
// parameter together, by their radii
export function comparedValues(results: ResultValue[][]): ComparedValue[] {
  const rows = new Map<string, ComparedValue>();
  results.forEach((values, i) => {
    for (const value of values) {
      const { title, unit } = value;
      const radius = value.radius === null ? null : Number(value.radius.toPrecision(6));
      const name = radius === null ? value.element : value.param;
      const key = JSON.stringify([name, radius, unit]);
      const row = rows.get(key) ?? {
        key,
        name,
        title,
        radius,
        unit,
        values: results.map(() => null),
      };
      row.values[i] = value;
      rows.set(key, row);
    }
  });
  const names = [...new Set([...rows.values()].map((row) => row.name))];
  return [...rows.values()].sort(
    (a, b) => names.indexOf(a.name) - names.indexOf(b.name) || (a.radius ?? 0) - (b.radius ?? 0),
  );
}

// What the library says of the parameters of the best fits of runs (the
// recipes of these, their paths; null: none), by name, in their order
export function useParamFacts(best: (string | null)[]): Map<string, ParamFacts>[] {
  const recipes = usePieces(best) as (Options | undefined)[];
  const descriptions = useSetupDescriptions(
    best.map((path, i) => ({ path: path ?? '', setup: recipes[i] })),
  );
  return descriptions.map((description, i) => {
    const recipe = recipes[i] ?? {};
    const [galaxies, lenses] = (['galaxies', 'lenses'] as const).map((section) =>
      itemsOf(recipe, section).map((item) => item.options ?? {}),
    );
    const groups = groupsOf(description?.parameters ?? [], recipe, { galaxies, lenses }, undefined);
    return new Map(
      groups.flatMap(({ title: group, params }) =>
        params.map((param) => [
          param.name,
          { title: param.title, group, radii: radiiOf(param, galaxies) },
        ]),
      ),
    );
  });
}

// The radii of the rings that the values of a parameter are of: those of
// its component, if it has one value for each (null: it has not)
export function radiiOf(
  { owner: [section, galaxy, part, component], size }: { owner: (string | number)[]; size: number },
  galaxies: (Options | null)[],
): number[] | null {
  if (section !== 'galaxies' || part !== 'components') return null;
  const radii = ringRadii(componentsOf(galaxies[Number(galaxy)] ?? {})[Number(component)]?.rnodes);
  return size > 1 && radii.length === size ? radii : null;
}
