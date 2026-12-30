// The kind of row that an option needs, read from its schema and its value.
//
// An option can take several forms, e.g. a number or a table. The row has the form of the present
// value, or the simplest form if there is no value. If no row can edit the value, the value is
// shown and kept. A text in place of a number is shown in the box of the number, and marked.
import {
  choicesOf,
  membersOf,
  resolveRef,
  typeOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import { isObject } from '@/shared/lib/options';

export interface Choice {
  value: unknown;
  title: string;
}

// Numbers. `takes` has the schemas with their bounds.
type Numbers =
  // One number. isListed: The configuration can also give it as a list with one item, e.g. along a
  // slit.
  | { kind: 'number'; takes: Schema[]; isListed: boolean }
  // One number for each of a few axes. hasOneForAll: A single number can stand for all axes.
  | { kind: 'axes'; takes: Schema[]; count: number; hasOneForAll: boolean }
  // A list with any number of numbers
  | { kind: 'numbers'; takes: Schema[] };

export type Reading =
  | Numbers
  | { kind: 'choice'; choices: Choice[] }
  // A choice from a list, or numbers
  | { kind: 'choiceOrNumbers'; choices: Choice[]; numbers: Numbers }
  | { kind: 'switch' }
  // A text with a number and its unit. units: The units that the option takes, by their kind.
  | { kind: 'quantity'; units: Record<string, string[]> }
  // A number or a list of numbers, with any unit
  | { kind: 'measure' }
  | { kind: 'text' }
  | { kind: 'file' }
  // Names that the user types
  | { kind: 'names' }
  // The name of a part of this piece, or of a piece of the project. takesOne, takesSeveral: Whether
  // the option takes a single name, and a list of names.
  | { kind: 'references'; to: string; takesOne: boolean; takesSeveral: boolean }
  // An object with options of its own, or a list of such objects
  | { kind: 'group'; node: Schema }
  | { kind: 'groups'; node: Schema }
  // A member of a family, with its type and options, or one of a few choices; or a list of members
  | { kind: 'member'; family: string; choices: Choice[] }
  | { kind: 'members'; family: string }
  // The name of a piece of the project, in place of a member of the family
  | { kind: 'piece'; family: string }
  | { kind: 'kept' };

export type ReadingKind = Reading['kind'];

export function readingOf(node: Schema, value: unknown, defs: Defs): Reading {
  const forms = formsIn(node, defs);
  if (typeof node.references === 'string')
    return {
      kind: 'references',
      to: node.references,
      takesOne: forms.some((form) => form.node.type === 'string'),
      takesSeveral: forms.some((form) => isList(form.node)),
    };
  const whole = readAs(forms, defs);
  if (whole?.kind === 'choice') return whole;
  const family = forms.find((form) => form.family !== null && !isList(form.node))?.family;
  const candidates = [
    ...(whole ? [whole] : []),
    ...(family ? [{ kind: 'piece', family } as const] : []),
    ...simplestFirst(forms).flatMap((form) => readAs([form], defs) ?? []),
  ];
  const isNone = value === undefined || value === null;
  const read = candidates.find((reading) =>
    isNone ? reading.kind !== 'piece' : holds(reading, value),
  );
  // A text in place of a number, e.g. 'abc', is an error. The box of the number shows it and marks
  // it.
  const isPlain = !isObject(value) && !Array.isArray(value);
  const number = isPlain ? candidates.find(({ kind }) => kind === 'number') : undefined;
  return read ?? number ?? { kind: 'kept' };
}

// Whether the option must be given
export function isRequired(node: Schema): boolean {
  const forms = node.anyOf as Schema[] | undefined;
  return node.default === undefined && !forms?.some((form) => form.type === 'null');
}

// One form of the values of an option, with its reference resolved. family: The family that the
// value, or each item of a list, is a member of; null if there is none.
interface Form {
  node: Schema;
  family: string | null;
}

// The forms of an option, without null. Nested choices of forms are flattened.
function formsIn(node: Schema, defs: Defs): Form[] {
  const resolved = resolveRef(node, defs);
  if (Array.isArray(resolved.anyOf))
    return (resolved.anyOf as Schema[]).flatMap((form) => formsIn(form, defs));
  if (resolved.type === 'null') return [];
  return [{ node: resolved, family: familyOf(isList(resolved) ? itemsOf(resolved) : node, defs) }];
}

// The family that a schema refers to: a definition whose members have types. Null if it is no
// family.
function familyOf(node: Schema, defs: Defs): string | null {
  const name = typeof node.$ref === 'string' ? node.$ref.replace('#/$defs/', '') : null;
  return name !== null &&
    defs[name] &&
    membersOf(defs[name], defs).some((member) => typeOf(member) !== undefined)
    ? name
    : null;
}

const isPath = (node: Schema) => node.format === 'path';
const isList = (node: Schema) => node.type === 'array';
const itemsOf = (list: Schema) => (isObject(list.items) ? (list.items as Schema) : {});

const simplestFirst = (forms: Form[]) => {
  const isPlain = ({ node }: Form) => ['string', 'boolean'].includes(String(node.type));
  const rank = (form: Form) => (isNumeric(form.node) ? 0 : isPlain(form) ? 1 : 2);
  return forms.toSorted((a, b) => rank(a) - rank(b));
};

// The kind of row for several forms together; undefined if no row fits them all
function readAs(forms: Form[], defs: Defs): Reading | undefined {
  const nodes = forms.map((form) => form.node);
  if (nodes.length === 0) return undefined;
  const choices = choicesOf(nodes.length === 1 ? nodes[0] : { oneOf: nodes });
  if (choices) return { kind: 'choice', choices };
  const named = nodes.flatMap((node) => choicesOf(node) ?? []);
  const others = forms.filter((form) => !choicesOf(form.node));
  const { family } = others[0];
  if (family !== null && others.every((form) => form.family === family))
    return others.some((form) => isList(form.node))
      ? { kind: 'members', family }
      : { kind: 'member', family, choices: named };
  const numbers = numbersOf(others.map((form) => form.node));
  if (numbers) return named.length ? { kind: 'choiceOrNumbers', choices: named, numbers } : numbers;
  if (named.length) return undefined;
  const group = groupOf(nodes, defs);
  if (group) return { kind: 'groups', node: group };
  if (nodes.some(isPath) && nodes.every((node) => isPath(node) || node.type === 'object'))
    return { kind: 'file' };
  if (nodes.every((node) => node.type === 'string')) return textOf(nodes);
  return nodes.length === 1 ? plainOf(nodes[0]) : undefined;
}

// The kind of numbers that the forms take together: one number, one for each axis, or a list
function numbersOf(nodes: Schema[]): Numbers | undefined {
  const lists = nodes.filter((node) => isList(node) && isNumeric(itemsOf(node)));
  const single = nodes.filter(isNumeric);
  if (lists.length + single.length < nodes.length) return undefined;
  if (lists.length === 0) return { kind: 'number', takes: single, isListed: false };
  if (single.length > 0 && lists.every((list) => list.maxItems === 1))
    return { kind: 'number', takes: single, isListed: true };
  const takes = [...single, ...lists.map(itemsOf)];
  const count = lists[0].minItems === lists[0].maxItems ? Number(lists[0].minItems) : null;
  return count !== null && count >= 2 && count <= MOST_AXES
    ? { kind: 'axes', takes, count, hasOneForAll: single.length > 0 }
    : { kind: 'numbers', takes };
}

// With more axes than this, the numbers are typed as a list
const MOST_AXES = 4;

// Whether a form is a number, or can be one. The level of a noise, for example, can be a number or
// a map.
const isNumeric = ({ type }: Schema) =>
  type === 'number' || type === 'integer' || (Array.isArray(type) && type.includes('number'));

// The object with options that a list repeats, e.g. an exposure of a slitless spectrograph. The
// option can also give one such object without a list.
function groupOf(nodes: Schema[], defs: Defs): Schema | undefined {
  const list = nodes.find(isList);
  const group = list && resolveRef(itemsOf(list), defs);
  const isSame = (node: Schema) => JSON.stringify(node) === JSON.stringify(group);
  return group && isGroup(group) && nodes.every((node) => node === list || isSame(node))
    ? group
    : undefined;
}

const isGroup = (node: Schema) =>
  node.type === 'object' && isObject(node.properties) && typeOf(node) === undefined;

function textOf(nodes: Schema[]): Reading {
  const quantity = nodes.find((node) => node.format === 'quantity');
  return quantity
    ? { kind: 'quantity', units: (quantity.unitKinds ?? {}) as Record<string, string[]> }
    : { kind: 'text' };
}

// The kind of row for a single form that is no choice, number or member
function plainOf(node: Schema): Reading | undefined {
  if (node.type === 'boolean') return { kind: 'switch' };
  if (isList(node) && itemsOf(node).type === 'string') return { kind: 'names' };
  if (node.type !== 'object' || !isObject(node.properties)) return undefined;
  return Object.keys(node.properties).sort().join() === 'unit,value'
    ? { kind: 'measure' }
    : { kind: 'group', node };
}

// Whether the row of a reading can show the value
function holds(reading: Reading, value: unknown): boolean {
  const are = (test: (each: unknown) => boolean) => Array.isArray(value) && value.every(test);
  const isNumber = (each: unknown) => typeof each === 'number';
  const isText = (each: unknown) => typeof each === 'string';
  const isOneOf = (choices: Choice[]) => choices.some((choice) => choice.value === value);
  switch (reading.kind) {
    case 'number':
      return isNumber(value) || (reading.isListed && are(isNumber));
    case 'axes':
      return (reading.hasOneForAll && isNumber(value)) || are(isNumber);
    case 'numbers':
      return are(isNumber);
    case 'choice':
      return isOneOf(reading.choices);
    case 'choiceOrNumbers':
      return isOneOf(reading.choices) || holds(reading.numbers, value);
    case 'switch':
      return typeof value === 'boolean';
    case 'quantity':
    case 'text':
    case 'piece':
      return isText(value);
    case 'file':
      return isText(value) || isObject(value);
    case 'names':
      return are(isText);
    case 'references':
      return isText(value) || are(isText);
    case 'measure':
    case 'group':
      return isObject(value);
    case 'groups':
    case 'members':
      return isObject(value) || are(isObject);
    case 'member':
      return isObject(value) || isOneOf(reading.choices);
    case 'kept':
      return true;
  }
}
