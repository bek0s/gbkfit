// The values of runs as rows: those of a running fit so far, and those of several results side by
// side. A row has the same quantity for all results.
import type { FittedElement, MassScale, ResultValue } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';
import type { Ends } from './result';

/**
 * The values of the best point of a running fit so far. They have no errors and no start values
 * yet.
 */
export function valuesSoFar(
  elements: FittedElement[],
  best: Record<string, number>,
): ResultValue[] {
  return elements
    .filter(({ name }) => name in best)
    .map((element) => ({
      ...element,
      start: null,
      value: best[element.name],
      estimate: 'best_fit',
      best_fit: best[element.name],
      error: null,
      is_constrained: true,
      at_limit: null,
      is_unmoved: false,
    }));
}

/**
 * A free value with the name for a plot. The name is the title of the parameter, with the radius of
 * a ring. If other values have the same name, the title of the group is added.
 */
export type NamedValue = ResultValue & { label: string };

/** The free values of a result. `groups` are its groups (see groupsOf). */
export function freeValues(
  values: ResultValue[],
  groups: { title: string; params: ResultValue[] }[],
): NamedValue[] {
  const free = values.filter(({ state }) => state === 'free');
  const named = free.map(valueTitle);
  return free.map((value, i) => {
    const isAlone = named.filter((name) => name === named[i]).length === 1;
    const group = groups.find(({ params }) => params.includes(value));
    return { ...value, label: isAlone || !group ? named[i] : `${named[i]}, ${group.title}` };
  });
}

/** The title of a value, with the radius if it belongs to a ring. */
export function valueTitle({ name, title, radius }: ResultValue): string {
  return `${title ?? name}${radius === null ? '' : ` at ${significant(radius, 4)}″`}`;
}

/**
 * Whether two values differ by more than their errors. The errors on the sides towards each other
 * count. Angles are compared the short way round.
 */
export function apart(a: ResultValue, b: ResultValue): boolean {
  if (a.value === null || b.value === null || !a.error || !b.error) return false;
  const turns = a.period === null ? 0 : Math.round((a.value - b.value) / a.period) * a.period;
  const away = b.value + turns - a.value;
  const [towardsB, towardsA] =
    away > 0 ? [a.error.above, b.error.below] : [a.error.below, b.error.above];
  return Math.abs(away) > Math.hypot(towardsA, towardsB);
}

/** A value for the table of a file. */
export type TabledValue = Pick<
  ResultValue,
  'name' | 'title' | 'radius' | 'unit' | 'value' | 'limits' | 'state'
> & { error: Ends | null };

/** The scales of a component of the mass of a galaxy. */
export interface MassValues {
  /** The name of the component. */
  component: string;
  /**
   * What the derived values of a fit have before their own names: the name of the galaxy
   * and a dot, or nothing if the fit has one galaxy.
   */
  prefix: string;
  scales: MassScale[];
}

/** The scales of a component as values, by the names that derived values of a fit use. */
export function massValuesOf({ prefix, scales }: MassValues): TabledValue[] {
  return scales
    .filter(({ value }) => value !== null)
    .map((scale) => ({
      name: `${prefix}${scale.name}`,
      title: null,
      radius: scale.radius,
      unit: scale.unit,
      value: scale.value,
      error: scale.error,
      limits: null,
      state: 'derived',
    }));
}

/**
 * A quantity of several results: a parameter or one of its elements, in one unit. The values of
 * rings are matched by the radius and not by the number of the ring.
 */
export interface ComparedValue {
  key: string;
  /** The name of the value, or, for rings, the name of the parameter. */
  name: string;
  title: string | null;
  radius: number | null;
  unit: string | null;
  /** The value of each result; null if a result does not have it. */
  values: (ResultValue | null)[];
}

/**
 * The values of several results side by side. The rows of the rings of a parameter come together,
 * in the order of the radii.
 */
export function comparedValues(results: ResultValue[][]): ComparedValue[] {
  const rows = new Map<string, ComparedValue>();
  results.forEach((values, i) => {
    for (const value of values) {
      const { title, unit } = value;
      const radius = value.radius === null ? null : Number(value.radius.toPrecision(6));
      const name = radius === null ? value.name : value.parameter;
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
