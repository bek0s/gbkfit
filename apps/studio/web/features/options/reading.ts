// What an option of the library's schema is, as its row shows it: read of its
// node and of the value it has. An option can take values of several forms,
// e.g. a number or a table; its row is of the form that its value has, or,
// while it has none, of the simplest one. A value of no form that a row can
// edit is kept as it is, but a text where a number goes is shown in the box of
// the number, marked.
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

// Numbers, which the nodes say the bounds of
type Numbers =
  // One; also given in a list of one, e.g. along a slit
  | { kind: 'number'; takes: Schema[]; isListed: boolean }
  // One for each of a few axes; one for all of them, if it can be
  | { kind: 'axes'; takes: Schema[]; count: number; hasOneForAll: boolean }
  // Any number of them
  | { kind: 'numbers'; takes: Schema[] };

export type Reading =
  | Numbers
  | { kind: 'choice'; choices: Choice[] }
  // One of a few choices, or numbers of its own
  | { kind: 'choiceOrNumbers'; choices: Choice[]; numbers: Numbers }
  | { kind: 'switch' }
  // A number with its unit in one text; the units it takes, by their kind
  | { kind: 'quantity'; units: Record<string, string[]> }
  // A number, or numbers, and any unit
  | { kind: 'measure' }
  | { kind: 'text' }
  | { kind: 'file' }
  // Names, typed
  | { kind: 'names' }
  // The name of a part of the piece, or of a piece of the project, or several
  | { kind: 'references'; to: string; takesOne: boolean; takesSeveral: boolean }
  // Options of its own, or a list of such
  | { kind: 'group'; node: Schema }
  | { kind: 'groups'; node: Schema }
  // A member of a family, of a type, or one of a few choices beside them; or a
  // list of members
  | { kind: 'member'; family: string; choices: Choice[] }
  | { kind: 'members'; family: string }
  // A piece of the project, by its name, in place of a member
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
  // A text where a number goes, e.g. 'abc', is wrong: the box of the number says so
  const isPlain = !isObject(value) && !Array.isArray(value);
  const number = isPlain ? candidates.find(({ kind }) => kind === 'number') : undefined;
  return read ?? number ?? { kind: 'kept' };
}

// Whether an option must be given
export function isRequired(node: Schema): boolean {
  const forms = node.anyOf as Schema[] | undefined;
  return node.default === undefined && !forms?.some((form) => form.type === 'null');
}

// One of the forms of the values of an option, its references followed, and the
// family it is a member of, or its items, if they are of one
interface Form {
  node: Schema;
  family: string | null;
}

// The forms of an option but none, choices of choices flattened
function formsIn(node: Schema, defs: Defs): Form[] {
  const resolved = resolveRef(node, defs);
  if (Array.isArray(resolved.anyOf))
    return (resolved.anyOf as Schema[]).flatMap((form) => formsIn(form, defs));
  if (resolved.type === 'null') return [];
  return [{ node: resolved, family: familyOf(isList(resolved) ? itemsOf(resolved) : node, defs) }];
}

// The family that a node refers to: a definition whose members are of types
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

// What some forms are together (undefined: they have no row together)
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

// Numbers, as one or a few axes take them, or as a list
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

// The most numbers that have a box each
const MOST_AXES = 4;

// A number, or of several types of which one is a number, e.g. a level that can
// be a map
const isNumeric = ({ type }: Schema) =>
  type === 'number' || type === 'integer' || (Array.isArray(type) && type.includes('number'));

// The options of a group of which there can be a list, and maybe one alone, e.g.
// the exposures of a slitless spectrograph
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

// A form that is alone
function plainOf(node: Schema): Reading | undefined {
  if (node.type === 'boolean') return { kind: 'switch' };
  if (isList(node) && itemsOf(node).type === 'string') return { kind: 'names' };
  if (node.type !== 'object' || !isObject(node.properties)) return undefined;
  return Object.keys(node.properties).sort().join() === 'unit,value'
    ? { kind: 'measure' }
    : { kind: 'group', node };
}

// Whether a value is one that a row of a reading can show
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
