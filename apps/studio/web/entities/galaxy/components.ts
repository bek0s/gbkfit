// Reads the components of a galaxy from its options: their names, their lines and their rings. The
// options are changed by paths (see Path).
import { asList, getAt, isObject, type Options, type Path } from '@/shared/lib/options';

// The components of a galaxy
export function componentsOf(options: Options): Options[] {
  return asList(options.components);
}

// The name of a component, or a name made of its place if it has none
export function componentName(component: Options | undefined, index: number): string {
  return typeof component?.name === 'string' && component.name
    ? component.name
    : `component ${index + 1}`;
}

// The lines or bands of a component, as a list. A line is the name of a line in the catalogue, or
// has options of its own ({name, rest}).
export function lineList(value: unknown): unknown[] {
  if (value === undefined || value === null) return [];
  return Array.isArray(value) ? value : [value];
}

// The name of a line, from the catalogue or from its options
export function lineName(line: unknown): string {
  return typeof line === 'string' ? line : String((line as Options | null)?.name ?? '?');
}

// The galaxy with the coefficients of the self-absorption matched to the lines of each component. A
// component with one unnamed line has one set of traits. With named lines there are traits for each
// name. A line that is new gets the traits of the first line, or uniform ones.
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

// The radii of rings, given in one of the forms of the library's Nodes: a list of radii, a number
// `len` of radii from 0 to `max`, or a radius every `sep` from 0 to the first one at or beyond
// `max`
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

// The radii of the rings of the component that owns something, e.g. a parameter with a value for
// each ring; null if the owner has no rings or is not in a component
export function ringsOf(options: Options, owner: Path): number[] | null {
  if (owner[0] !== 'components' || typeof owner[1] !== 'number') return null;
  const radii = ringRadii(getAt(options, ['components', owner[1], 'rnodes']));
  return radii.length > 0 ? radii : null;
}
