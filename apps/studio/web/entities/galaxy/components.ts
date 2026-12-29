// The options of a galaxy as plain data (as its block holds them): its
// components, and their names, lines and rings (read and changed by paths;
// see Path).
import { asList, getAt, isObject, type Options, type Path } from '@/entities/library/schema';

// The components of a galaxy
export function componentsOf(options: Options): Options[] {
  return asList(options.components);
}

// The name of a component (that of its options; else of its place)
export function componentName(component: Options | undefined, index: number): string {
  return typeof component?.name === 'string' && component.name
    ? component.name
    : `component ${index + 1}`;
}

// The lines (or bands) of a component as a list: names (of the
// catalogue), or lines of options ({name, rest})
export function lineList(value: unknown): unknown[] {
  if (value === undefined || value === null) return [];
  return Array.isArray(value) ? value : [value];
}

// The name of a line: its name in the catalogue, or that of its options
export function lineName(line: unknown): string {
  return typeof line === 'string' ? line : String((line as Options | null)?.name ?? '?');
}

// The galaxy with the coefficients of the self-absorption of each
// component in step with its lines: of one unnamed line, one set of
// traits; of named lines, the traits of each by its name (kept where it
// had them; else those of the first, or uniform).
export function withOpacitiesInStep(options: Options): Options {
  if (options.components === undefined) return options;
  let changed = false;
  const next = componentsOf(options).map((c) => {
    const opacity = c.self_absorption;
    if (!isObject(opacity)) return c;
    const names = lineList(c.lines).map(lineName);
    const given = opacity.coefficients;
    const byLine = isObject(given) && !('type' in given);
    const single = byLine ? Object.values(given)[0] : given;
    const fallback = single ?? { type: 'uniform' };
    const coefficients =
      names.length === 0
        ? fallback
        : Object.fromEntries(
            names.map((name) => [name, (byLine ? given[name] : undefined) ?? fallback]),
          );
    if (JSON.stringify(coefficients) === JSON.stringify(given)) return c;
    changed = true;
    return { ...c, self_absorption: { ...opacity, coefficients } };
  });
  return changed
    ? { ...options, components: Array.isArray(options.components) ? next : next[0] }
    : options;
}

// The radii of rings of any form (see the library's Nodes): every sep from
// 0 to the first at or beyond max, len of them from 0 to max, or those
// given
export function ringRadii(value: unknown): number[] {
  if (Array.isArray(value)) return value.map(Number).filter(Number.isFinite);
  if (!isObject(value)) return [];
  const max = Number(value.max);
  const sep = Number(value.sep);
  const len = Number(value.len);
  if (!(max > 0)) return [];
  if (sep > 0 && sep <= max) {
    const n = Math.ceil(max / sep - 1e-9);
    return Array.from({ length: n + 1 }, (_, i) => i * sep);
  }
  if (len >= 2) return Array.from({ length: len }, (_, i) => (i * max) / (len - 1));
  return [];
}

// The radii of the rings of the component that owns something, e.g. a parameter
// with a value for each (null: it has no rings, or is of no component)
export function ringsOf(options: Options, owner: Path): number[] | null {
  if (owner[0] !== 'components' || typeof owner[1] !== 'number') return null;
  const radii = ringRadii(getAt(options, ['components', owner[1], 'rnodes']));
  return radii.length > 0 ? radii : null;
}

// A round step near a value (1, 2 or 5 times a power of 10)
export function roundStep(value: number): number {
  const power = 10 ** Math.floor(Math.log10(value));
  const lead = value / power;
  return (lead < 1.5 ? 1 : lead < 3.5 ? 2 : lead < 7.5 ? 5 : 10) * power;
}
