// Gives an observation another type, or the type and the sampling of a dataset.
import { startOfMember } from '@/entities/library/newItems';
import {
  formsOfNode,
  memberOf,
  membersOf,
  propertiesOf,
  resolveRef,
  typeOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import { isObject, objectAt, withKey, type Options } from '@/shared/lib/options';
import { samplingKeys } from './sections';

// Give an observation the sampling of a dataset (see the server's /observations/of-dataset). Each
// option in `sampling` replaces that of the observation. null removes an option that the data only
// give in a fit, e.g. their regions. All other options stay, e.g. the channels of the cube that
// maps are measured from.
export function withSampling(options: Options, sampling: Options): Options {
  return Object.entries(sampling).reduce(
    (next, [key, value]) => withKey(next, key, value ?? undefined),
    options,
  );
}

// Make an observation match a dataset (see the server's /observations/of-dataset). It gets the type
// and the sampling of the data, and their beam as its PSF if they have one. Its other options stay
// if the type accepts them.
export function likeDataset(
  options: Options,
  given: { type: string; sampling: Options; psf: Options | null },
  defs: Defs | undefined,
): Options {
  const next = withSampling(
    options.type === given.type ? options : unsampledAs(options, given.type, defs),
    given.sampling,
  );
  return given.psf
    ? { ...next, instrument: { ...objectAt(next, 'instrument'), psf: given.psf } }
    : next;
}

// Give an observation another type, with the sampling that a new observation of this type has. A
// type that measures maps from a cube gets no number of channels, so that the channels cover all
// velocities of the data in a fit.
function unsampledAs(options: Options, type: string, defs: Defs | undefined): Options {
  const to = memberOf(defs, 'observation', type);
  const { spectral, ...start } = startOfMember(to);
  const kept = retypedObservation(
    options,
    memberOf(defs, 'observation', options.type),
    to,
    type,
    defs,
  );
  const others = Object.entries(kept).filter(([key]) => !samplingKeys(to).includes(key));
  return {
    type,
    ...start,
    ...(isObject(spectral) && { spectral: withKey(spectral, 'size', undefined) }),
    ...Object.fromEntries(others),
  };
}

// Give an observation another type. `from` and `to` are the schemas of the two types. An option
// stays if both types accept it in the same way (see keptValue). An option that differs gets the
// value from the library's example, e.g. a slit has one number of pixels and an image has two. An
// option that the new type does not have is removed, e.g. the LSF of a cube for an image.
export function retypedObservation(
  options: Options,
  from: Schema | undefined,
  to: Schema | undefined,
  type: string,
  defs: Defs | undefined,
): Options {
  const before = from ? propertiesOf(from) : {};
  const after = to ? propertiesOf(to) : {};
  const kept: Options = {};
  for (const [key, value] of Object.entries(options)) {
    if (key === 'type' || !(key in after) || !(key in before) || !defs) continue;
    const next = keptValue(value, before[key], after[key], defs);
    if (next !== undefined) kept[key] = next;
  }
  const begun = Object.entries(startOfMember(to)).filter(
    ([key]) => key in options || !(key in before),
  );
  return { type, ...Object.fromEntries(begun), ...kept };
}

// The value of an option for another type, or undefined if nothing of it can be kept. `from` and
// `to` are the nodes of the option in the schemas of the two types. The value is kept if the two
// nodes accept the same values, or if the new one accepts the value's type, e.g. a tracer of lines.
// From a set of options, e.g. an instrument, the options are kept that both accept.
function keptValue(value: unknown, from: Schema, to: Schema, defs: Defs): unknown {
  if (JSON.stringify(shape(from, defs)) === JSON.stringify(shape(to, defs))) return value;
  if (!isObject(value)) return undefined;
  if (typeof value.type === 'string') return takesType(to, value.type, defs) ? value : undefined;
  const source = objectForm(from, defs);
  const target = objectForm(to, defs);
  if (!source || !target) return undefined;
  const before = propertiesOf(source);
  const after = propertiesOf(target);
  const kept: Options = {};
  for (const [key, item] of Object.entries(value)) {
    if (!(key in before) || !(key in after)) continue;
    const next = keptValue(item, before[key], after[key], defs);
    if (next !== undefined) kept[key] = next;
  }
  return Object.keys(kept).length > 0 ? kept : undefined;
}

// What a node of the schema accepts, to compare two nodes. Titles, descriptions, examples and
// defaults are left out, and references are followed.
function shape(node: unknown, defs: Defs, depth = 0): unknown {
  if (Array.isArray(node)) return node.map((item) => shape(item, defs, depth));
  if (!isObject(node) || depth > 12) return node;
  const resolved = typeof node.$ref === 'string' ? resolveRef(node, defs) : node;
  return Object.fromEntries(
    Object.entries(resolved)
      .filter(([key]) => !['title', 'description', 'examples', 'default'].includes(key))
      .map(([key, item]) => [key, shape(item, defs, depth + 1)]),
  );
}

// Whether a node of the schema accepts a type of a family, either directly or as a member of a
// family
function takesType(node: Schema, type: string, defs: Defs): boolean {
  return formsOfNode(node, defs).some(
    (form) => typeOf(form) === type || membersOf(form, defs).some((m) => typeOf(m) === type),
  );
}

// The form of a node that is a set of options without a type; undefined if there is none
function objectForm(node: Schema, defs: Defs): Schema | undefined {
  return formsOfNode(node, defs).find((form) => form.properties && typeOf(form) === undefined);
}
