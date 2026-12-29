// What the observations of a fit see: at the position of each, names of galaxies and of
// components ('galaxy.component', or the component alone of the only galaxy), or null for
// everything. Without the section, every observation sees everything.
import type { Options } from '@/entities/library/schema';
import { itemsOf } from './items';
import { ofEach, withPositions } from './positions';

function seensOf(setup: Options): (string[] | null)[] {
  const value = setup.seen;
  if (!Array.isArray(value)) return [];
  return value.map((item) =>
    typeof item === 'string' ? [item] : Array.isArray(item) ? item.map(String) : null,
  );
}

// What the observation at an index sees, null for everything
export function seenOf(setup: Options, index: number): string[] | null {
  return seensOf(setup)[index] ?? null;
}

// The setup with what its observations see changed, given the names that each sees. One
// left without a name sees everything.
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

// The setup with a galaxy renamed in what its observations see: its name, and the galaxy
// of its components. One named from none, as a second galaxy comes, now qualifies the
// names of its components; one that loses its name, as the only one left, takes it off
// them, and is itself everything.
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

// The setup with a galaxy taken out of what its observations see. One that saw nothing
// else sees everything.
export function withoutSeen(setup: Options, galaxy: string): Options {
  return withSeens(setup, (seens) =>
    seens.map((names) => names && names.filter((entry) => entry.split('.', 1)[0] !== galaxy)),
  );
}
