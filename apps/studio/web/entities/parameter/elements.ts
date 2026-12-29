// The elements of a parameter, as its values of the rings of a disk: what its property says
// of each, and the property that says so of all.
import { isObject, type Options } from '@/entities/library/schema';
import type { Param } from './param';
import { resized } from './resample';

// Fixed to a number, or free by its options, {value, min, ...}
export type Element = number | Options;

// Every element of a parameter by its property, or by its default without one; null where
// it is set otherwise, as one tied or solved
export function elementsOf(
  property: unknown,
  param: Pick<Param, 'size' | 'default'>,
): Element[] | null {
  const given = resized(property ?? param.default ?? 0, param.size);
  const each = Array.from({ length: param.size }, (_, i) => elementAt(given, i));
  return each.every(isElement) ? each : null;
}

function isElement(value: unknown): value is Element {
  return typeof value === 'number' || (isObject(value) && !('solve' in value));
}

// What a property says of the element at an index: the '*' lists of a free one have an item
// for each
function elementAt(property: unknown, i: number): unknown {
  if (Array.isArray(property)) return property[i];
  if (!isObject(property)) return property;
  return Object.fromEntries(
    Object.entries(property).map(([key, option]) =>
      key.startsWith('*') && Array.isArray(option) ? [key.slice(1), option[i]] : [key, option],
    ),
  );
}

// The property of elements, as short as the library writes it: one for all if they are
// alike; the options that free ones share once, and those that differ in '*' lists; else a
// list of them
export function propertyOf(elements: Element[]): unknown {
  if (areAlike(elements)) return elements[0];
  if (!elements.every(isObject)) return elements;
  const keys = Object.keys(elements[0]);
  const haveSameKeys = elements.every(
    (element) => Object.keys(element).length === keys.length && keys.every((key) => key in element),
  );
  if (!haveSameKeys) return elements;
  return Object.fromEntries(
    keys.map((key) => {
      const options = elements.map((element) => element[key]);
      return areAlike(options) ? [key, options[0]] : [`*${key}`, options];
    }),
  );
}

function areAlike(values: unknown[]): boolean {
  const first = JSON.stringify(values[0]);
  return values.every((value) => JSON.stringify(value) === first);
}

// An element at another value, as free or fixed as it was
export function withValue(element: Element, value: number): Element {
  return isObject(element) ? { ...element, value } : value;
}

// The property of a parameter with its elements, or only the one at an index, freed or
// fixed at their values. One freed takes the options that the free ones share; while none
// is free it has none, and a fit takes the limits of its description.
export function withFreedom(
  property: unknown,
  param: Pick<Param, 'size' | 'default'>,
  isFree: boolean,
  at?: number,
): unknown {
  const elements = elementsOf(property, param);
  if (elements === null) return property;
  const others = elements.filter(isObject);
  const shared = Object.entries(others[0] ?? {}).filter(
    ([key]) => key !== 'value' && freeOption(others, key) !== SEVERAL,
  );
  const freed = (element: Element) =>
    isObject(element) ? element : { ...Object.fromEntries(shared), value: element };
  const fixed = (element: Element) => {
    if (!isObject(element)) return element;
    return typeof element.value === 'number' ? element.value : (param.default ?? 0);
  };
  return propertyOf(
    elements.map((element, i) => {
      if (at !== undefined && i !== at) return element;
      return isFree ? freed(element) : fixed(element);
    }),
  );
}

// What an option of free elements is when they do not share it
export const SEVERAL = 'several';

// An option of the free elements of a property, as min or prior: the one that they all
// have, undefined for none, or SEVERAL
export function freeOption(property: unknown, key: string): unknown {
  const each = freeOptions(property, key);
  return areAlike(each) ? each[0] : SEVERAL;
}

function freeOptions(property: unknown, key: string): unknown[] {
  if (Array.isArray(property))
    return property.filter(isObject).map((item) => freeOption(item, key));
  if (!isObject(property)) return [];
  const listed = property[`*${key}`];
  return Array.isArray(listed) ? listed : [property[key] ?? undefined];
}

// The property of free elements with one option for all of them, or without it for undefined
export function withFreeOption(property: unknown, key: string, value: unknown): unknown {
  if (Array.isArray(property)) return property.map((item) => withFreeOption(item, key, value));
  if (!isObject(property)) return property;
  const { [key]: _, [`*${key}`]: __, ...rest } = property;
  return value === undefined ? rest : { ...rest, [key]: value };
}
