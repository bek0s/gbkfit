// The values of the results of runs as rows: of a run so far, and of several
// runs side by side, each row the same quantity in all of them.
import type { MassScale } from '@/entities/galaxy/massScales';
import type { FittedElement, ResultValue } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';
import type { Ends } from './result';

/**
 * The values of a run so far: of what it fits, those of its best point, without
 * errors or where they started yet.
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
 * A free value of a result as a plot names it: by its title, with the ring it is
 * of, if any, and what makes it, if others have the same title.
 */
export type NamedValue = ResultValue & { label: string };

/** The free values of a result, of its groups (see groupsOf). */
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

/** What a value is called: its title, with the ring it is of, if any. */
export function valueTitle({ name, title, radius }: ResultValue): string {
  return `${title ?? name}${radius === null ? '' : ` at ${significant(radius, 4)}″`}`;
}

/**
 * Whether two values are known to differ by more than their errors, those
 * towards each other; of angles, the short way round.
 */
export function apart(a: ResultValue, b: ResultValue): boolean {
  if (a.value === null || b.value === null || !a.error || !b.error) return false;
  const turns = a.period === null ? 0 : Math.round((a.value - b.value) / a.period) * a.period;
  const away = b.value + turns - a.value;
  const [towardsB, towardsA] =
    away > 0 ? [a.error.above, b.error.below] : [a.error.below, b.error.above];
  return Math.abs(away) > Math.hypot(towardsA, towardsB);
}

/** A value as the table of a file has it. */
export type TabledValue = Pick<
  ResultValue,
  'name' | 'title' | 'radius' | 'unit' | 'value' | 'limits' | 'state'
> & { error: Ends | null };

/**
 * The scales of a component of the mass of a galaxy as values, named as the
 * derived values of a fit call them, after their galaxy (e.g. 'west.dark'), if
 * the component is given by one.
 */
export function massValuesOf({
  label,
  scales,
}: {
  label: string;
  scales: MassScale[];
}): TabledValue[] {
  return scales
    .filter(({ value }) => value !== null)
    .map((scale) => ({
      name: `${label.slice(0, -scale.component.length)}${scale.name}`,
      title: null,
      radius: scale.within,
      unit: scale.unit,
      value: scale.value,
      error: endsOf(scale),
      limits: null,
      state: 'derived',
    }));
}

/** The error of a scale of a mass (null: it has none). */
export function endsOf({ below, above }: MassScale): Ends | null {
  return below === null || above === null ? null : { below, above };
}

/**
 * A quantity of several results: a parameter, or one element of it, in one unit;
 * of rings, that at a radius, whichever ring of each result that is.
 */
export interface ComparedValue {
  key: string;
  /** Its name; of rings, that of the parameter. */
  name: string;
  title: string | null;
  radius: number | null;
  unit: string | null;
  /** null: a result has no such value. */
  values: (ResultValue | null)[];
}

/** The values of several results side by side, those of rings together, by their radii. */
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
