// The depth order of the galaxies of a fit. It is a list from front to back with names of galaxies
// and groups of galaxies. A group is {name: [galaxies]}.
import { isObject, withKey, type Options } from '@/shared/lib/options';

// The name and the galaxies of a group; null if the item is not a group
function groupOf(item: unknown): [string, unknown[]] | null {
  const entries = isObject(item) ? Object.entries(item) : [];
  if (entries.length !== 1) return null;
  const [[name, galaxies]] = entries;
  return Array.isArray(galaxies) ? [name, galaxies] : null;
}

// A depth order as text, e.g. 'arm › merger (a, b)'
export function depthText(order: unknown[]): string {
  return order
    .map((item) => {
      const group = groupOf(item);
      return group ? `${group[0]} (${group[1].join(', ')})` : String(item);
    })
    .join(' › ');
}

// The setup after a galaxy was renamed, or removed if the name is null, in the depth order. A group
// with only one galaxy left is replaced by this galaxy. An empty depth order is removed.
export function withDepthRenamed(setup: Options, old: string, name: string | null): Options {
  if (!Array.isArray(setup.depth_order)) return setup;
  const renamed = (names: unknown[]) =>
    names.flatMap((n) => (n !== old ? [n] : name === null ? [] : [name]));
  const order = setup.depth_order.flatMap((item) => {
    const group = groupOf(item);
    if (!group) return renamed([item]);
    const [title, galaxies] = group;
    const members = renamed(galaxies);
    return members.length < 2 && galaxies.length >= 2 ? members : [{ [title]: members }];
  });
  return withKey(setup, 'depth_order', order.length > 0 ? order : undefined);
}
