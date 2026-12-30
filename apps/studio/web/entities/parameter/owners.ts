// The owner of a parameter is the option of the piece that makes it, given by its path.
import { getAt, isObject, startsWith, type Options, type Path } from '@/shared/lib/options';
import type { Param } from './param';

// The path of an option as a text, e.g. for the key of a Map
export function ownerKey(owner: Path): string {
  return owner.join('/');
}

// The parameters of an option and of the options inside it. With `exact` only its own, e.g. the
// position of a component but not the parameters of its traits.
export function ownedBy(params: Param[], option: Path, exact = false): Param[] {
  return params.filter((p) =>
    exact ? ownerKey(p.owner) === ownerKey(option) : startsWith(p.owner, option),
  );
}

// The name of a parameter without the names of its component, its trait or its part of the mass,
// e.g. 'vt' for 'disk_vpt2_vt' and 'log_m' for 'mass_halo_log_m'
export function shortName({ key, owner }: Param, options: Options, siblings: Param[]): string {
  const [section, , list] = owner;
  if (section === 'gravity') return withoutPrefix(key, 'gravity');
  // A line or a band has one parameter, its ratio, e.g. 'nii6583 ratio'
  if (list === 'lines' || list === 'bands') return key.replace(/_ratio$/, ' ratio');
  // The parameter does not belong to a trait
  if (owner.length <= 3) return key;
  // If a trait has several parameters, their common prefix is removed. Otherwise the kind of the
  // trait with its number is removed, or the kind with its name.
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

// The longest common prefix of several names that ends with an underscore; empty for a single name
function commonPrefix(names: string[]): string {
  if (names.length < 2) return '';
  let prefix = names[0];
  for (const name of names) {
    while (!name.startsWith(prefix)) prefix = prefix.slice(0, -1);
  }
  return prefix.slice(0, prefix.lastIndexOf('_') + 1);
}
