// The parameters of a galaxy as the library describes them (see the
// server's POST /parameters), and their properties as a params block holds
// them (by key: a parameter's name, or its name and a subscript, e.g.
// 'disk_posa[0]'): a number fixes it (every element of a vector), a list
// gives each element its own, a string ties it to an expression, a dict
// frees it ({value, min, max, ...}; its keys that start with '*' are
// lists, one item per element), and null leaves it to a transform.
//
// The names and sizes of the parameters follow the options of the galaxy
// (e.g. its components' names, the place of a trait in its list, the
// number of rings), so that its properties are kept in step with them as
// they change (see transition).
import { getAt, isObject, startsWith, type Options, type Path } from '@/entities/library/schema';
import type { ParamInfo } from '@/shared/api/contract';
import { rangeOf, spanIn } from '@/shared/lib/values';

// A parameter as the server describes it (see ParamInfo): its owner the
// path of the option that makes it in its piece (e.g. ['components', 0,
// 'vptraits', 1]; ['components', 0]: the component itself)
export type Param = ParamInfo;

export type Properties = Record<string, unknown>;

// The name of the parameter of a key ('disk_posa[0:3]': 'disk_posa')
export function keyName(key: string): string {
  const at = key.indexOf('[');
  return (at < 0 ? key : key.slice(0, at)).trim();
}

// --- What a property sets ----------------------------------------------

// How a property sets a parameter, as the screen edits it: fixed or free
// values (one per element, or one for all; held: how many of them are
// fixed among free ones), tied to an expression, solved from the data (by
// the options of its solve), or otherwise (e.g. left to a transform; kept
// as it is)
export type Setting =
  | { kind: 'fixed'; values: number[] }
  | { kind: 'free'; values: number[]; held: number }
  | { kind: 'tied'; expression: string }
  | { kind: 'solved'; solve: Options }
  | { kind: 'other' };

// The setting of a parameter by its properties (that of its name; keys
// with subscripts are not edited here: 'other'), its values one per
// element (or one for all; none of a free one that has none)
export function settingOf(properties: Properties, param: Pick<Param, 'name' | 'default'>): Setting {
  const subscripted = Object.keys(properties).some(
    (key) => key !== param.name && keyName(key) === param.name,
  );
  const property = properties[param.name];
  if (subscripted) return { kind: 'other' };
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
  if (isObject(property) && isObject(property.solve))
    return { kind: 'solved', solve: property.solve };
  if (isObject(property) && !('solve' in property)) {
    const values = Array.isArray(property['*value'])
      ? (property['*value'] as unknown[])
      : [property.value].filter((v) => v !== undefined && v !== null);
    if (values.every((v) => typeof v === 'number'))
      return { kind: 'free', values: values as number[], held: 0 };
  }
  return { kind: 'other' };
}

// Properties with those of the parameters that they set nothing of: their
// defaults, which the boxes show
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

// The value of element i of a setting's values (one for all, or one each)
function valueAt(values: number[], i: number): number | undefined {
  return values.length === 1 ? values[0] : values[i];
}

// The values of every element of a parameter (its size), of a setting's
// values: one for all spread, or its own (resampled if of another size)
export function elementValues(values: number[], size: number): number[] {
  if (values.length === 0) return [];
  if (values.length === 1 || values.length === size)
    return values.length === size ? values : Array(size).fill(values[0]);
  return resample(values, size);
}

// The property of a parameter with its values (one for all: a number;
// else one each), its other properties kept (e.g. the limits of a free
// one)
export function withValues(property: unknown, param: Param, values: number[]): unknown {
  const one = values.every((v) => v === values[0]);
  const scalar = param.size === 1 || one;
  if (isObject(property)) {
    const { value: _, '*value': __, ...rest } = property;
    return scalar ? { ...rest, value: values[0] } : { ...rest, '*value': values };
  }
  if (Array.isArray(property) && property.some(isObject)) {
    // (free elements of their own, some fixed: each given its value)
    const each = elementValues(values, param.size);
    return propertyOf(each.map((v, i) => withValue((property[i] ?? property[0]) as Element, v)));
  }
  return scalar ? values[0] : values;
}

// --- Its elements ------------------------------------------------------

// An element of a parameter (e.g. its value of a ring) as its property
// sets it: fixed to a number, or free, by its options ({value, min, ...})
export type Element = number | Options;

// Every element of a parameter by its property (its default, without
// one); null of one set otherwise (e.g. tied, solved)
export function elementsOf(
  property: unknown,
  param: Pick<Param, 'size' | 'default'>,
): Element[] | null {
  const given = resized(property ?? param.default ?? 0, param.size);
  const each = Array.from({ length: param.size }, (_, i) =>
    Array.isArray(given) ? given[i] : isObject(given) ? elementAt(given, i) : given,
  );
  return each.every(
    (element) => typeof element === 'number' || (isObject(element) && !('solve' in element)),
  )
    ? (each as Element[])
    : null;
}

// The options of element i of free elements ('*' lists: one item each)
export function elementAt(property: Options, i: number): Options {
  return Object.fromEntries(
    Object.entries(property).map(([key, option]) =>
      key.startsWith('*') && Array.isArray(option) ? [key.slice(1), option[i]] : [key, option],
    ),
  );
}

// The property of a parameter of its elements, in short, as the library
// writes it: one for all if they are alike, the options that free ones
// share once, and those that differ in '*' lists; else a list of them
export function propertyOf(elements: Element[]): unknown {
  const text = elements.map((element) => JSON.stringify(element));
  if (text.every((t) => t === text[0])) return elements[0];
  if (!elements.every(isObject)) return elements;
  const keys = Object.keys(elements[0]);
  if (
    elements.some(
      (element) =>
        Object.keys(element).length !== keys.length || !keys.every((key) => key in element),
    )
  )
    return elements;
  return Object.fromEntries(
    keys.map((key) => {
      const options = elements.map((element) => element[key]);
      return options.every((option) => JSON.stringify(option) === JSON.stringify(options[0]))
        ? [key, options[0]]
        : [`*${key}`, options];
    }),
  );
}

// An element at another value, as free or fixed as it was
export function withValue(element: Element, value: number): Element {
  return isObject(element) ? { ...element, value } : value;
}

// The property of a parameter with its elements (or one: at) freed, or
// fixed, at their values: one freed takes the options that the free ones
// share (none free: none; a fit then takes the limits of its description)
export function withFreedom(
  property: unknown,
  param: Pick<Param, 'size' | 'default'>,
  free: boolean,
  at?: number,
): unknown {
  const elements = elementsOf(property, param);
  if (elements === null) return property;
  const others = elements.filter(isObject);
  const shared = others.length
    ? Object.keys(others[0]).filter((key) => key !== 'value' && freeOption(others, key) !== SEVERAL)
    : [];
  const freed = (value: number) => ({
    ...Object.fromEntries(shared.map((key) => [key, others[0][key]])),
    value,
  });
  return propertyOf(
    elements.map((element, i) => {
      if (at !== undefined && i !== at) return element;
      if (isObject(element))
        return free
          ? element
          : typeof element.value === 'number'
            ? element.value
            : (param.default ?? 0);
      return free ? freed(element) : element;
    }),
  );
}

// What an option of free elements is when they do not share it
export const SEVERAL = 'several';

// An option of the free elements of a property (e.g. min, prior; see the
// library's FreeElement): the one they all have (undefined: none), or
// SEVERAL
export function freeOption(property: unknown, key: string): unknown {
  const each = Array.isArray(property)
    ? property.filter(isObject).map((item) => freeOption(item, key))
    : isObject(property)
      ? Array.isArray(property[`*${key}`])
        ? (property[`*${key}`] as unknown[])
        : [property[key] ?? undefined]
      : [];
  return each.every((option) => JSON.stringify(option) === JSON.stringify(each[0]))
    ? each[0]
    : SEVERAL;
}

// The property of free elements with one option for all of them
// (undefined: none)
export function withFreeOption(property: unknown, key: string, value: unknown): unknown {
  if (Array.isArray(property)) return property.map((item) => withFreeOption(item, key, value));
  if (!isObject(property)) return property;
  const { [key]: _, [`*${key}`]: __, ...rest } = property;
  return value === undefined ? rest : { ...rest, [key]: value };
}

// --- Ties ------------------------------------------------------------------

// A name in an expression (e.g. of a parameter)
const NAME = /[A-Za-z_]\w*/g;

// An expression with its names replaced
export function withNames(expression: string, replaced: (name: string) => string): string {
  return expression.replace(NAME, replaced);
}

// What makes a parameter: the component (or the part of the mass) of a
// galaxy, or another item of its options (e.g. an observation of a fit)
function makerOf(owner: Path): string {
  const at = owner.findIndex((key) => key === 'components' || key === 'mass');
  return ownerKey(owner.slice(0, Math.max(at, 0) + 2));
}

// What a parameter is, whatever makes it (e.g. a position angle)
function kindOf(param: Pick<Param, 'name' | 'title' | 'unit'>): string {
  return `${param.title ?? param.name.slice(param.name.lastIndexOf('_') + 1)}, ${param.unit}`;
}

// The parameters that a parameter is offered to be tied to: the same one
// of the other components (e.g. their position angles), of its size or of
// one value; not those tied to it, directly or through others (a tie to
// one of them would go round in a circle), nor those solved, known only
// after them
export function tieChoices<
  P extends Pick<Param, 'name' | 'title' | 'size' | 'unit' | 'default' | 'owner'>,
>(param: P, params: P[], properties: Properties): P[] {
  const ties = Object.entries(properties).flatMap(([key, property]) =>
    [property]
      .flat()
      .flatMap((item) =>
        typeof item === 'string' ? [{ name: keyName(key), reads: item.match(NAME) ?? [] }] : [],
      ),
  );
  const followers = new Set([param.name]);
  for (let before = 0; before < followers.size;) {
    before = followers.size;
    for (const tie of ties)
      if (tie.reads.some((name) => followers.has(name))) followers.add(tie.name);
  }
  const [kind, maker] = [kindOf(param), makerOf(param.owner)];
  return params.filter(
    (p) =>
      kindOf(p) === kind &&
      makerOf(p.owner) !== maker &&
      (p.size === 1 || p.size === param.size) &&
      !followers.has(p.name) &&
      settingOf(properties, p).kind !== 'solved',
  );
}

// The values of a parameter tied to another, or to an element of it (e.g.
// 'gas_vsys', 'gas_posa[0]'): those of the other, which can be tied to a
// third; none of an expression (they are the fit's)
export function tiedValues(expression: string, properties: Properties, params: Param[]): number[] {
  const match = /^\s*([A-Za-z_]\w*)\s*(?:\[\s*(\d+)\s*\])?\s*$/.exec(expression);
  const other = match && params.find((p) => p.name === match[1]);
  if (!match || !other) return [];
  const setting = settingOf(properties, other);
  // (without the other: ties that go round in a circle end)
  const values =
    setting.kind === 'tied'
      ? tiedValues(
          setting.expression,
          properties,
          params.filter((p) => p !== other),
        )
      : 'values' in setting
        ? setting.values
        : [];
  const value = match[2] === undefined ? undefined : valueAt(values, Number(match[2]));
  return match[2] === undefined ? values : value === undefined ? [] : [value];
}

// --- Ranges ----------------------------------------------------------------

// The ends of the valid range of a parameter
export function validRange(param: Param): [number, number] {
  return rangeOf(param.range);
}

// The reach of the slider of a parameter: its valid range where it has
// one; else one period (as values are wrapped into it: see settled), or a
// reach of its unit (an angle, a velocity, a length within the field of
// the view), or about its default; never beyond its valid range (an end
// the range leaves out, a step in: see spanIn). Its step is round, about
// 1/200 of it.
export function sliderReach(
  param: Param,
  field: number,
): { min: number; max: number; step: number } {
  const [low, high] = validRange(param);
  const around = Math.abs(param.default ?? 0) || 1;
  const reach: [number, number] = param.period
    ? [0, param.period]
    : param.unit === 'deg'
      ? [0, 90]
      : param.unit === 'km / s'
        ? param.name.endsWith('vsys')
          ? [-500, 500]
          : [low >= 0 ? 0 : -400, 400]
        : param.unit === 'arcsec'
          ? [low >= 0 ? 0 : -field, field]
          : // (a logarithm, e.g. log_m: a few decades about its default)
            /(^|_)log_/.test(param.name)
            ? [(param.default ?? 0) - 3, (param.default ?? 0) + 3]
            : [low >= 0 ? 0 : -4 * around, 4 * around];
  const lowest = Math.max(low, reach[0]);
  const highest = Math.min(
    high,
    Number.isFinite(high) && !Number.isFinite(reach[1]) ? high : Math.max(reach[1], lowest + 1e-9),
  );
  const step = 10 ** Math.floor(Math.log10((highest - lowest || 1) / 200));
  const [min, max] = spanIn([lowest, highest], param, step);
  return { min, max, step };
}

// The span of the slider of a parameter at a value: its reach, or up to
// twice a value beyond it; and, of a parameter without a unit (e.g. a
// density), of values far smaller than it, about the value
export function naturalSpan(param: Param, value: number, field: number): [number, number] {
  const { min, max } = sliderReach(param, field);
  const [low, high] = validRange(param);
  const size = 2 * Math.abs(value);
  if (size > 0 && size < max / 50 && !param.unit && param.default && !Number.isFinite(high))
    return spanIn([low >= 0 ? 0 : -size, size], param, size / 200);
  return [
    value >= min ? min : Math.max(value > 0 ? value / 2 : -size, low),
    value <= max ? max : Math.min(size, high),
  ];
}

// The limits of a free parameter in a fit: its own (null: none), else the
// ends of its valid range, as the library takes them (null: it has none)
export function limitsOf(
  param: Param,
  own: [number | null, number | null],
): [number | null, number | null] {
  const [low, high] = validRange(param);
  return [
    own[0] ?? (Number.isFinite(low) ? low : null),
    own[1] ?? (Number.isFinite(high) ? high : null),
  ];
}

// The span of the slider of a parameter in a fit: a bit wider than its
// limits, so that both show on it with its value (an end without a limit:
// as in naturalSpan)
export function limitedSpan(
  param: Param,
  value: number,
  limits: [number | null, number | null],
  field: number,
): [number, number] {
  const natural = naturalSpan(param, value, field);
  const [low, high] = validRange(param);
  let [from, to] = [limits[0] ?? natural[0], limits[1] ?? natural[1]];
  if (from >= to)
    [from, to] =
      limits[1] === null
        ? [from, from + natural[1] - natural[0]]
        : [to - natural[1] + natural[0], to];
  const room = 0.2 * (to - from);
  return [
    Math.max(Math.min(limits[0] === null ? from : from - room, value), low),
    Math.min(Math.max(limits[1] === null ? to : to + room, value), high),
  ];
}

// Whether a type of prior says something of a parameter: a sine, of an
// inclination (a disk seen from anywhere); those of a scale, about zero or
// over decades, of a number that is never negative, and no angle
export function priorFits(type: string, param: Pick<Param, 'title' | 'unit' | 'range'>): boolean {
  if (type === 'sine') return param.title === 'Inclination';
  if (['log_uniform', 'half_gauss', 'half_cauchy'].includes(type))
    return param.unit !== 'deg' && (param.range.min ?? -1) >= 0;
  return true;
}

// --- Names -------------------------------------------------------------

// The name of a parameter in the part that owns it: without the prefixes
// of its component, its trait (or the name of a trait, of a line), or its
// mass component: e.g. 'vt' of 'disk_vpt2_vt', 'log_m' of 'mass_halo_log_m'
export function shortName(param: Param, options: Options, siblings: Param[]): string {
  const prefix = commonPrefix(
    siblings.filter((p) => ownerKey(p.owner) === ownerKey(param.owner)).map((p) => p.name),
  );
  const [section, index] = param.owner;
  let rest = param.name;
  if (section === 'components' && typeof index === 'number') {
    const name = componentNameAt(options, index);
    if (name !== null && rest.startsWith(`${name}_`)) rest = rest.slice(name.length + 1);
    // (of a line or a band, its ratio: 'nii6583 ratio')
    if (param.owner[2] === 'lines' || param.owner[2] === 'bands')
      return rest.replace(/_ratio$/, ' ratio');
    // (of a trait, its prefix: of its kind and place, or its kind and
    // name; that of all the parameters of the trait, up to an underscore,
    // if it has several, else its kind, its place and its name)
    if (param.owner.length > 3) {
      const own = prefix.length && prefix.endsWith('_') ? prefix : '';
      if (own && param.name.startsWith(own) && param.name.length > own.length)
        return param.name.slice(own.length);
      const trait = getAt(options, param.owner);
      const traitName = isObject(trait) && typeof trait.name === 'string' ? trait.name : null;
      rest = rest.replace(/^[a-z]+\d*_/, '');
      if (traitName !== null && rest.startsWith(`${traitName}_`))
        rest = rest.slice(traitName.length + 1);
      return rest;
    }
  } else if (section === 'mass' && typeof index === 'number') {
    const owner = options.mass;
    const item = Array.isArray(owner) ? owner[index] : owner;
    const name = isObject(item) ? item.name : undefined;
    if (typeof name === 'string' && rest.startsWith(`mass_${name}_`))
      rest = rest.slice(`mass_${name}_`.length);
  } else if (section === 'gravity') rest = rest.replace(/^gravity_/, '');
  return rest;
}

// The longest prefix of names ending at an underscore (several names: their
// common one; one: none)
function commonPrefix(names: string[]): string {
  if (names.length < 2) return '';
  let prefix = names[0];
  for (const name of names) {
    while (!name.startsWith(prefix)) prefix = prefix.slice(0, -1);
  }
  return prefix.slice(0, prefix.lastIndexOf('_') + 1);
}

function componentNameAt(options: Options, index: number): string | null {
  const components = options.components;
  const component = Array.isArray(components)
    ? components[index]
    : index === 0
      ? components
      : undefined;
  return isObject(component) && typeof component.name === 'string' ? component.name : null;
}

function ownerKey(owner: Path): string {
  return owner.join('/');
}

// The parameters an option makes: those it owns, or (exact) only those of
// the option itself (e.g. the position of a component, not its traits)
export function ownedBy(params: Param[], option: Path, exact = false): Param[] {
  return params.filter((p) =>
    exact ? ownerKey(p.owner) === ownerKey(option) : startsWith(p.owner, option),
  );
}

// --- Keeping the properties in step with the galaxy ------------------------

// The values of a list resampled to another size: linearly by the places
// of their elements (their radii, if given for both; else evenly), beyond
// the ends the end values; numbers only (others: the nearest)
export function resample(
  values: unknown[],
  size: number,
  from?: number[],
  to?: number[],
): number[] {
  const n = values.length;
  if (n === 0 || size <= 0) return [];
  const x0 = from && from.length === n ? from : values.map((_, i) => (n === 1 ? 0 : i / (n - 1)));
  const x1 =
    to && to.length === size && from && from.length === n
      ? to
      : Array.from({ length: size }, (_, i) => (size === 1 ? 0 : i / (size - 1)));
  return x1.map((x) => {
    if (x <= x0[0]) return values[0] as number;
    if (x >= x0[n - 1]) return values[n - 1] as number;
    let j = 1;
    while (x0[j] < x) j++;
    const [a, b] = [values[j - 1], values[j]];
    if (typeof a !== 'number' || typeof b !== 'number')
      return (x - x0[j - 1] < x0[j] - x ? a : b) as number;
    const t = (x - x0[j - 1]) / (x0[j] - x0[j - 1]);
    return a + t * (b - a);
  });
}

// A property of a parameter of another size: its lists (of values, of
// free elements, or its '*' lists) resampled; one of a scalar, its first
function resized(property: unknown, size: number, from?: number[], to?: number[]): unknown {
  const fit = (list: unknown[]) =>
    size === 1 ? list[0] : list.length === size ? list : resampleAny(list, size, from, to);
  if (Array.isArray(property)) return fit(property);
  if (isObject(property)) {
    const copy: Options = {};
    for (const [key, value] of Object.entries(property)) {
      if (key.startsWith('*') && Array.isArray(value)) {
        if (size === 1) copy[key.slice(1)] = value[0];
        else copy[key] = fit(value);
      } else copy[key] = value;
    }
    return copy;
  }
  return property;
}

// A list resampled (see resample), its items not numbers the nearest
function resampleAny(list: unknown[], size: number, from?: number[], to?: number[]): unknown[] {
  if (list.every((v) => typeof v === 'number')) return resample(list, size, from, to);
  const places = resample(
    list.map((_, i) => i),
    size,
    from,
    to,
  );
  return places.map((p) => list[Math.round(p)]);
}

// How the parameters of a galaxy changed with an edit of its options:
// those of an option moved (e.g. the second velocity trait, now the first,
// as the first was removed) by a map of the paths of options (null: gone)
export type OwnerMap = (owner: Path) => Path | null;

// The parameters of a galaxy of which the library makes only some parts,
// for an error in the others: those of the parts made, and those of the
// others as they were before (of the options they moved to since, if they
// are still there), in the order they were
export function withPartsBefore(
  before: Param[],
  made: Param[],
  moved: OwnerMap | null,
  options: Options,
): Param[] {
  // (a part: a component, a mass, or an option of the galaxy)
  const part = (owner: Path) => owner.slice(0, typeof owner[1] === 'number' ? 2 : 1);
  const partKey = (p: Param) => ownerKey(part(p.owner));
  const known = new Set(made.map(partKey));
  const kept = before
    .map((p) => ({ ...p, owner: moved ? moved(p.owner) : p.owner }))
    .filter(
      (p): p is Param =>
        p.owner !== null &&
        (known.has(ownerKey(part(p.owner))) || getAt(options, part(p.owner)) !== undefined),
    );
  const keys = [...new Set([...kept, ...made].map(partKey))];
  return keys.flatMap((key) => (known.has(key) ? made : kept).filter((p) => partKey(p) === key));
}

// The properties of a galaxy in step with a change of its parameters (of
// one valid description to the next): the properties of parameters moved
// (by the map of their owners; matched in the order of the library among
// those of the same owner) renamed, of those gone removed, and of those of
// another size resampled (of a component, by the radii of its rings, if
// given before and after). Keys the parameters before did not have are
// kept as they are.
export function transition(
  properties: Properties,
  before: Param[],
  after: Param[],
  moved: OwnerMap | null,
  radii: { before: (component: number) => number[]; after: (component: number) => number[] },
): Properties {
  const known = new Map(after.map((p) => [p.name, p]));
  const renames = new Map<string, Param>();
  if (moved) {
    // (by owner: a parameter of the same name, if it has one; else, if the
    // owner has as many parameters as before (e.g. renamed), the one in
    // its place)
    const group = (params: Param[], key: (p: Param) => string | null) => {
      const groups = new Map<string, Param[]>();
      for (const p of params) {
        const k = key(p);
        if (k !== null) groups.set(k, [...(groups.get(k) ?? []), p]);
      }
      return groups;
    };
    const newByOwner = group(after, (p) => ownerKey(p.owner));
    const oldByOwner = group(before, (p) => {
      const owner = moved(p.owner);
      return owner === null ? null : ownerKey(owner);
    });
    for (const [owner, olds] of oldByOwner) {
      const news = newByOwner.get(owner) ?? [];
      const names = new Set(news.map((p) => p.name));
      olds.forEach((p, i) => {
        if (names.has(p.name)) renames.set(p.name, known.get(p.name)!);
        else if (olds.length === news.length && !olds.some((o) => names.has(o.name)))
          renames.set(p.name, news[i]);
      });
    }
  }
  const was = new Map(before.map((p) => [p.name, p]));
  const result: Properties = {};
  // (the keys of renamed parameters go first, so that a rename into a name
  // that is also renamed away does not lose either)
  const entries = Object.entries(properties);
  for (const [key, value] of entries) {
    const name = keyName(key);
    const old = was.get(name);
    if (old === undefined) {
      if (!(key in result)) result[key] = value;
      continue;
    }
    // (moved: to its match, or, its option in place, to its own name if it
    // still has it; gone with its option, or without a match elsewhere)
    let target: Param | undefined;
    if (moved) {
      const owner = moved(old.owner);
      target =
        owner === null
          ? undefined
          : (renames.get(name) ??
            (ownerKey(owner) === ownerKey(old.owner) ? known.get(name) : undefined));
    } else target = known.get(name);
    if (target === undefined) continue;
    const newKey = target.name + key.slice(name.length);
    let next = value;
    if (target.size !== old.size) {
      const component =
        typeof target.owner[1] === 'number' && target.owner[0] === 'components'
          ? target.owner[1]
          : null;
      const oldComponent =
        typeof old.owner[1] === 'number' && old.owner[0] === 'components' ? old.owner[1] : null;
      const from = oldComponent === null ? undefined : radii.before(oldComponent);
      const to = component === null ? undefined : radii.after(component);
      next = resized(
        value,
        target.size,
        from?.length === old.size ? from : undefined,
        to?.length === target.size ? to : undefined,
      );
    }
    result[newKey] = next;
  }
  return result;
}

// The properties to render a galaxy at: those of its parameters alone, of
// their sizes (a list of another size resampled), without keys of
// subscripts out of their place (the rest are for the library to read);
// the free ones at their values, whatever their limits in a fit
export function forRender(properties: Properties, params: Param[]): Properties {
  const known = new Map(params.map((p) => [p.name, p]));
  const result: Properties = {};
  for (const [key, value] of Object.entries(properties)) {
    const param = known.get(keyName(key));
    if (!param) continue;
    const setting = settingOf({ [param.name]: value }, param);
    const at = setting.kind === 'free' ? withValues(undefined, param, setting.values) : value;
    if (at === undefined) continue;
    if (key === param.name) result[key] = resized(at, param.size);
    else if (param.size > 1) result[key] = at;
  }
  return result;
}
