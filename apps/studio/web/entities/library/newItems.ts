// New items of the families of the library, and items given another type.
import { freeName } from '@/shared/lib/freeName';
import { isObject, type Options } from '@/shared/lib/options';
import {
  memberOf,
  membersOf,
  propertiesOf,
  requiredOf,
  typeOf,
  type Defs,
  type Schema,
} from './schema';

// The options a new member of a family starts with but its type (its
// example, see membersOf), if any
export function startOfMember(member: Schema | undefined): Options {
  const example = (member?.examples as unknown[] | undefined)?.[0];
  if (!isObject(example)) return {};
  const { type: _, ...rest } = example;
  return rest;
}

// A new item of a type of a family: what the library starts it with (see
// startOfMember), and the options given; named apart from the names given
// (those of its list), if it must be named
export function startOf(
  defs: Defs | undefined,
  family: string,
  type: string,
  names: string[] = [],
  extra: Options = {},
): Options {
  const member = memberOf(defs, family, type);
  const start: Options = { type, ...startOfMember(member), ...extra };
  if (requiredOf(member).includes('name') && start.name === undefined)
    start.name = freeName(type, names);
  return start;
}

// An item given another type (one of the type already stays as it is): it
// keeps the options of the old that the new type has too (e.g. the zmax
// and name of a height trait), and starts those it requires that it does
// not have as the library starts them (see startOf and retypedAs)
export function retyped(
  defs: Defs | undefined,
  family: string,
  item: unknown,
  type: string,
): Options {
  if (isObject(item) && item.type === type) return item;
  const forms = defs?.[family]
    ? membersOf(defs[family], defs).filter((m) => typeOf(m) === type)
    : [];
  return forms.length === 0
    ? { type }
    : retypedAs(forms, isObject(item) ? item : {}, startOf(defs, family, type));
}

// The options of an item as it takes a type, of the forms of the type and
// of what the library starts it with: of the form whose required options
// the item all has (e.g. a Moffat PSF by its alpha), else of that which
// the start is of (e.g. one by its FWHM); its own that the form has too,
// and else, of those it requires, those of the start
function retypedAs(forms: Schema[], old: Options, start: Options): Options {
  const needs = (form: Schema) => requiredOf(form).filter((key) => key !== 'type');
  const form =
    forms.find((m) => needs(m).length > 0 && needs(m).every((key) => key in old)) ??
    forms.find((m) => needs(m).every((key) => key in start)) ??
    forms[0];
  const begun = Object.entries(start).filter(
    ([key]) => key === 'type' || needs(form).includes(key),
  );
  const kept = Object.entries(old).filter(([key]) => key !== 'type' && key in propertiesOf(form));
  return { ...Object.fromEntries(begun), ...Object.fromEntries(kept) };
}
