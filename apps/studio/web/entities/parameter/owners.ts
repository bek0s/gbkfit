// What owns a parameter: the option of its piece that makes it, by its path.
import { getAt, isObject, startsWith, type Options, type Path } from '@/shared/lib/options';
import type { Param } from './param';

// The path of an option as a key, as of a Map
export function ownerKey(owner: Path): string {
  return owner.join('/');
}

// The parameters that an option makes: those that it and the options in it own, or, exact,
// only its own, as the position of a component without the parameters of its traits
export function ownedBy(params: Param[], option: Path, exact = false): Param[] {
  return params.filter((p) =>
    exact ? ownerKey(p.owner) === ownerKey(option) : startsWith(p.owner, option),
  );
}

// The name of a parameter of a galaxy, without the prefixes of its component, its trait or
// its part of the mass: 'vt' of 'disk_vpt2_vt', 'log_m' of 'mass_halo_log_m'
export function shortName({ key, owner }: Param, options: Options, siblings: Param[]): string {
  const [section, , list] = owner;
  if (section === 'gravity') return withoutPrefix(key, 'gravity');
  // Of a line or a band, its ratio: 'nii6583 ratio'
  if (list === 'lines' || list === 'bands') return key.replace(/_ratio$/, ' ratio');
  // Of no trait
  if (owner.length <= 3) return key;
  // The prefix of a trait is that of all its parameters, where it has several; else its
  // kind and its place, or its kind and its name
  const own = commonPrefix(ownedBy(siblings, owner, true).map((p) => p.key));
  if (own !== '' && key.length > own.length) return key.slice(own.length);
  return withoutPrefix(key.replace(/^[a-z]+\d*_/, ''), nameOf(getAt(options, owner)));
}

function nameOf(option: unknown): string | null {
  return isObject(option) && typeof option.name === 'string' ? option.name : null;
}

function withoutPrefix(name: string, prefix: string | null): string {
  return prefix !== null && name.startsWith(`${prefix}_`) ? name.slice(prefix.length + 1) : name;
}

// The longest prefix of several names that ends at an underscore; none of one name
function commonPrefix(names: string[]): string {
  if (names.length < 2) return '';
  let prefix = names[0];
  for (const name of names) {
    while (!name.startsWith(prefix)) prefix = prefix.slice(0, -1);
  }
  return prefix.slice(0, prefix.lastIndexOf('_') + 1);
}
