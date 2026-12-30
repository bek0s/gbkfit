// The elements of a parameter with several values, e.g. one for each ring of a disk. A property can
// say what all elements have in common, so there are functions to read each element from a property
// and to write a property for all.
import { isObject, type Options } from '@/shared/lib/options';
import type { Param } from './param';
import { resized } from './resample';

// One element: a number if it is fixed, or its options {value, min, ...} if it is free
export type Element = number | Options;

// The elements of a parameter, from its property or else from its default; null if it is not set by
// numbers, e.g. if it is tied or solved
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

// The part of a property that belongs to the element at an index. An option whose key starts with
// '*' has a list with an item for each element.
function elementAt(property: unknown, i: number): unknown {
  if (Array.isArray(property)) return property[i];
  if (!isObject(property)) return property;
  return Object.fromEntries(
    Object.entries(property).map(([key, option]) =>
      key.startsWith('*') && Array.isArray(option) ? [key.slice(1), option[i]] : [key, option],
    ),
  );
}

// The property for some elements, in the shortest form that the library reads. Equal elements are
// written once. For free elements, an option that they share is written once, and one that differs
// becomes a '*' list. Otherwise the property is a list of the elements.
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

// An element with another value. It stays free or fixed.
export function withValue(element: Element, value: number): Element {
  return isObject(element) ? { ...element, value } : value;
}

// Free or fix all elements of a parameter, or only the one at an index. The values stay. An element
// that is freed gets the options that all free elements share. If no other element is free it gets
// none, and a fit then uses the limits from the description of the parameter.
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

// The value of an option that differs between the free elements
export const SEVERAL = 'several';

// The value of an option of the free elements, e.g. min or prior; undefined if none has the option,
// and SEVERAL if they differ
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

// Set an option of all free elements, or remove it with undefined
export function withFreeOption(property: unknown, key: string, value: unknown): unknown {
  if (Array.isArray(property)) return property.map((item) => withFreeOption(item, key, value));
  if (!isObject(property)) return property;
  const { [key]: _, [`*${key}`]: __, ...rest } = property;
  return value === undefined ? rest : { ...rest, [key]: value };
}
