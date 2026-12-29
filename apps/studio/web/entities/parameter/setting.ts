// What a property sets a parameter to, as the screens edit it.
import { isObject, type Options } from '@/entities/library/schema';
import { propertyOf, withValue, type Element } from './elements';
import { keyName, type Param, type Properties } from './param';
import { resample, resized } from './resample';

// Fixed or free values, one per element or one for all; a tie to an expression; a solve
// from the data, by its options; or what the screens keep as it is, as a parameter left to
// a transform
export type Setting =
  | { kind: 'fixed'; values: number[] }
  // Held is how many of its values are fixed among the free ones
  | { kind: 'free'; values: number[]; held: number }
  | { kind: 'tied'; expression: string }
  | { kind: 'solved'; solve: Options }
  | { kind: 'other' };

// The setting of a parameter: of the property of its name, as keys with subscripts are not
// edited here. A free one without values has none.
export function settingOf(properties: Properties, param: Pick<Param, 'name' | 'default'>): Setting {
  const isSubscripted = Object.keys(properties).some(
    (key) => key !== param.name && keyName(key) === param.name,
  );
  if (isSubscripted) return { kind: 'other' };
  const property = properties[param.name];
  if (property === undefined)
    return { kind: 'fixed', values: param.default === null ? [] : [param.default] };
  if (typeof property === 'number') return { kind: 'fixed', values: [property] };
  if (typeof property === 'string') return { kind: 'tied', expression: property };
  if (Array.isArray(property)) {
    const values = property.map((v) => (isObject(v) ? v.value : v));
    if (!values.every((v) => typeof v === 'number')) return { kind: 'other' };
    const held = property.filter((v) => typeof v === 'number').length;
    return held === property.length ? { kind: 'fixed', values } : { kind: 'free', values, held };
  }
  if (!isObject(property)) return { kind: 'other' };
  if (isObject(property.solve)) return { kind: 'solved', solve: property.solve };
  if ('solve' in property) return { kind: 'other' };
  const values: unknown[] = Array.isArray(property['*value'])
    ? property['*value']
    : [property.value].filter((v) => v !== undefined && v !== null);
  return values.every((v) => typeof v === 'number')
    ? { kind: 'free', values, held: 0 }
    : { kind: 'other' };
}

// Properties with those of the parameters that they set nothing of: their defaults, which
// the boxes show
export function withDefaults(
  properties: Properties,
  params: Pick<Param, 'name' | 'default'>[],
): Properties {
  const given = new Set(Object.keys(properties).map(keyName));
  const others = params.filter((p) => p.default !== null && !given.has(p.name));
  return { ...properties, ...Object.fromEntries(others.map((p) => [p.name, p.default])) };
}

// How many parameters properties set nothing of, of those with a default
export function lackingOf(
  properties: Properties,
  params: Pick<Param, 'name' | 'default'>[],
): number {
  return Object.keys(withDefaults(properties, params)).length - Object.keys(properties).length;
}

// The value of each element of a parameter, given its size, of the values of a setting: one
// for all is spread, and those of another size are resampled
export function elementValues(values: number[], size: number): number[] {
  if (values.length === size) return values;
  return values.length === 1 ? Array(size).fill(values[0]) : resample(values, size);
}

// The property of a parameter with its values: a number for one for all, else one each. Its
// other options stay, as the limits of a free one.
export function withValues(property: unknown, param: Param, values: number[]): unknown {
  const isOne = param.size === 1 || values.every((v) => v === values[0]);
  if (isObject(property)) {
    const { value: _, '*value': __, ...rest } = property;
    return isOne ? { ...rest, value: values[0] } : { ...rest, '*value': values };
  }
  if (Array.isArray(property) && property.some(isObject)) {
    // Some elements are free and some fixed: each is given its value
    const each = elementValues(values, param.size);
    return propertyOf(each.map((v, i) => withValue((property[i] ?? property[0]) as Element, v)));
  }
  return isOne ? values[0] : values;
}

// The properties to render a galaxy at: those of its parameters alone, at their sizes, the
// free ones at their values whatever their limits in a fit. A subscript of a scalar is left
// out; those of a vector are the library's to read.
export function forRender(properties: Properties, params: Param[]): Properties {
  const known = new Map(params.map((p) => [p.name, p]));
  const result: Properties = {};
  for (const [key, property] of Object.entries(properties)) {
    const param = known.get(keyName(key));
    if (!param) continue;
    const setting = settingOf({ [param.name]: property }, param);
    const at = setting.kind === 'free' ? withValues(undefined, param, setting.values) : property;
    if (at === undefined) continue;
    if (key === param.name) result[key] = resized(at, param.size);
    else if (param.size > 1) result[key] = at;
  }
  return result;
}
