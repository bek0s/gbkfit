// The galaxies and components that each observation of a fit sees. An item is a list of names: a
// galaxy, a component as 'galaxy.component', or only the component if the fit has a single galaxy.
// With null, or without the section, an observation sees everything.
import type { Options } from '@/shared/lib/options';
import { itemsOf } from './items';
import { ofEach, withPositions } from './positions';

function seensOf(setup: Options): (string[] | null)[] {
  const value = setup.seen;
  if (!Array.isArray(value)) return [];
  return value.map((item) =>
    typeof item === 'string' ? [item] : Array.isArray(item) ? item.map(String) : null,
  );
}

// The names that the observation at an index sees; null for everything
export function seenOf(setup: Options, index: number): string[] | null {
  return seensOf(setup)[index] ?? null;
}

// The setup with changed names. `change` gets the names for each observation. An observation
// without any names left sees everything.
export function withSeens(
  setup: Options,
  change: (seens: (string[] | null)[]) => (string[] | null)[],
): Options {
  const count = itemsOf(setup, 'observations').length;
  const seens = change(ofEach(seensOf(setup), count));
  return withPositions(
    setup,
    'seen',
    seens.map((names) => (names?.length ? names : null)),
  );
}

export function withSeen(setup: Options, index: number, names: string[] | null): Options {
  return withSeens(setup, (seens) => seens.with(index, names));
}

// The setup after a galaxy was renamed. The names of the galaxy and of its components change. `old`
// is null if the single galaxy had no name; its components then get the name of the galaxy in
// front. `name` is null if the galaxy, now the only one, loses its name; its components then have
// no prefix, and the galaxy itself is left out.
export function withSeenRenamed(setup: Options, old: string | null, name: string | null): Options {
  const rename = (entry: string): string | null => {
    const [galaxy, component] = entry.includes('.') ? entry.split('.', 2) : [null, entry];
    if (old === null) return name !== null && galaxy === null ? `${name}.${component}` : entry;
    if (galaxy === old) return name === null ? component : `${name}.${component}`;
    return entry !== old ? entry : name;
  };
  return withSeens(setup, (seens) =>
    seens.map((names) => names && names.flatMap((entry) => rename(entry) ?? [])),
  );
}

// The setup after a galaxy was removed. An observation that saw only this galaxy now sees
// everything.
export function withoutSeen(setup: Options, galaxy: string): Options {
  return withSeens(setup, (seens) =>
    seens.map((names) => names && names.filter((entry) => entry.split('.', 1)[0] !== galaxy)),
  );
}
