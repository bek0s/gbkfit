// New items for the options of the library, and items that get another type.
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

// The options that a new item starts with, without its type. They come from the library's example
// for the type (see membersOf).
export function startOfMember(member: Schema | undefined): Options {
  const example = (member?.examples as unknown[] | undefined)?.[0];
  if (!isObject(example)) return {};
  const { type: _, ...rest } = example;
  return rest;
}

// A new item of a type: the library's example, with the options in `extra` over it. If the item
// needs a name, it gets one that is not among `names`.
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

// Give an item another type. The item keeps the options that the new type has too, e.g. the zmax
// and the name of a height trait. Required options that it does not have are taken from the
// library's example. An item that already has the type is returned as it is.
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

// The options of an item that gets a type with several forms, e.g. a Moffat PSF that is given by
// its alpha or by its FWHM. The form is the first one whose required options the item has already.
// If there is none, it is the form of the library's example. The item keeps its options that this
// form knows. Missing required options are taken from the example.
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
