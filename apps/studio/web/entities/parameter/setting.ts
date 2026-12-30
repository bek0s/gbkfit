// What a property says about a parameter, in the form that the screens edit.
import { isObject, type Options } from '@/shared/lib/options';
import { propertyOf, withValue, type Element } from './elements';
import { keyName, type Param, type Properties } from './param';
import { resample, resized } from './resample';

// A parameter can be fixed or free, with one value for all elements or one for each. It can be tied
// to an expression, or solved from the data. Any other property is kept as it is and not edited
// here, e.g. null, which leaves the parameter to a transform.
export type Setting =
  | { kind: 'fixed'; values: number[] }
  // `held` is the number of elements that are fixed while others are free
  | { kind: 'free'; values: number[]; held: number }
  | { kind: 'tied'; expression: string }
  | { kind: 'solved'; solve: Options }
  | { kind: 'other' };

// The setting of a parameter from its property. A parameter that has properties for single
// elements, with a subscript in the key, is not edited here. A free parameter without a value has
// no values.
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

// Properties to which the default of every parameter without a property is added, because the boxes
// show the defaults
export function withDefaults(
  properties: Properties,
  params: Pick<Param, 'name' | 'default'>[],
): Properties {
  const given = new Set(Object.keys(properties).map(keyName));
  const others = params.filter((p) => p.default !== null && !given.has(p.name));
  return { ...properties, ...Object.fromEntries(others.map((p) => [p.name, p.default])) };
}

// The number of parameters that have a default but no property
export function lackingOf(
  properties: Properties,
  params: Pick<Param, 'name' | 'default'>[],
): number {
  return Object.keys(withDefaults(properties, params)).length - Object.keys(properties).length;
}

// The value of each element. A single value is used for all elements, and a list of another length
// is resampled.
export function elementValues(values: number[], size: number): number[] {
  if (values.length === size) return values;
  return values.length === 1 ? Array(size).fill(values[0]) : resample(values, size);
}

// The property of a parameter with new values: one number if they are all equal, or a list. Its
// other options stay, e.g. the limits of a free parameter.
export function withValues(property: unknown, param: Param, values: number[]): unknown {
  const isOne = param.size === 1 || values.every((v) => v === values[0]);
  if (isObject(property)) {
    const { value: _, '*value': __, ...rest } = property;
    return isOne ? { ...rest, value: values[0] } : { ...rest, '*value': values };
  }
  if (Array.isArray(property) && property.some(isObject)) {
    // Some elements are free and some are fixed. Each gets its own value.
    const each = elementValues(values, param.size);
    return propertyOf(each.map((v, i) => withValue((property[i] ?? property[0]) as Element, v)));
  }
  return isOne ? values[0] : values;
}

// The properties to render a galaxy with: only those of its parameters, in the right sizes. Free
// parameters are at their values, without their limits. The library reads a key with a subscript
// itself. For a parameter with a single value such a key is left out.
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
