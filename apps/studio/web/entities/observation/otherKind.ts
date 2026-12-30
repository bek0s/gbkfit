// An observation given another kind, or the kind and the sampling of a dataset.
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

// An observation given the sampling of a dataset (see the server's
// /observations/of-dataset): each option the data give, in place of its
// own, or removed if they give it only in a fit (null: e.g. their
// regions); its others stay (e.g. the channels of the cube that maps are
// measured from)
export function withSampling(options: Options, sampling: Options): Options {
  return Object.entries(sampling).reduce(
    (next, [key, value]) => withKey(next, key, value ?? undefined),
    options,
  );
}

// An observation like a dataset (what the data give one of their kind: see
// the server's /observations/of-dataset): of their kind, on their
// sampling, seen with their beam, if they have one; what else it has stays,
// as its kind takes it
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

// An observation given another kind, its sampling that which the kind
// starts with. The channels of the cube that maps are measured from are
// not given a number: they then cover the velocities of the data of a fit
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

// An observation given another kind (the member of each, from and to):
// the options it has that the new kind takes alike are kept (see keptValue);
// of those it has otherwise, or that its kind does not have, the new kind
// has what it starts with (e.g. a slit one number of pixels, for the two of
// an image); the others are dropped (e.g. for an image, the LSF of a cube)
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

// A value of an option (of the schema node from) as one of the schema
// node to takes it (undefined if it takes none of it): the value, if
// the two are alike (but their words, see shape) or the option to takes
// its type (e.g. a tracer of lines); of an object, its options that the
// object of to takes alike (e.g. the parts of an instrument)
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

// What a schema node takes, without its words (titles, descriptions,
// examples, defaults), its references resolved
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

// Whether a schema node takes a value of a type of a family: one of its
// forms is of the type, or is a family with a member of it
function takesType(node: Schema, type: string, defs: Defs): boolean {
  return formsOfNode(node, defs).some(
    (form) => typeOf(form) === type || membersOf(form, defs).some((m) => typeOf(m) === type),
  );
}

// The form of a schema node that is an object of options, if any
function objectForm(node: Schema, defs: Defs): Schema | undefined {
  return formsOfNode(node, defs).find((form) => form.properties && typeOf(form) === undefined);
}
