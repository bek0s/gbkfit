// Reads the components of a galaxy from its options: their names and their lines. The options are
// changed by paths (see Path).
import { asList, isObject, type Options } from '@/shared/lib/options';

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
