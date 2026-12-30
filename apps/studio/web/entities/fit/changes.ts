// The changes between two recipes of a fit (see the server's /recipe-changes) as short texts, e.g.
// 'halo profile: Burkert → NFW', 'disk_posa: fixed → free' or '+ wind (Cone of lines)'. Parts have
// their names. Options and types have their titles from the schema.
import {
  choicesOf,
  membersOf,
  optionTitle,
  propertiesOf,
  resolveRef,
  typeOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import type { RecipeChange } from '@/shared/api/contract';
import { inSentence, significant } from '@/shared/lib/format';
import { isObject } from '@/shared/lib/options';

// A change for the texts. An absent option counts as null.
interface Change extends Pick<RecipeChange, 'path' | 'owners'> {
  before: unknown;
  after: unknown;
}

export interface ChangeTexts {
  // The changes of whole parts come first. If an option set has many changes, they are one text.
  short: string[];
  all: string[];
}

// The lists of a recipe, and the word for an item that has no name
const PIECES: Record<string, string> = {
  galaxies: 'galaxy',
  components: 'component',
  lenses: 'lens',
  observations: 'observation',
  datasets: 'dataset',
};

// Options that are left out of the texts, because the options inside them say enough
const PLAIN = new Set(['instrument', 'params', 'properties']);

// If an option set has more changes than this, only their number is given
const OPTIONS_CAP = 2;

export function changeTexts(recipeChanges: RecipeChange[], schema: Schema): ChangeTexts {
  const defs = (schema.$defs ?? {}) as Defs;
  const changes = recipeChanges.map(({ path, owners, before, after }): Change => ({
    path,
    owners,
    before: before?.value ?? null,
    after: after?.value ?? null,
  }));
  // When a part is added, removed or gets another type, its parameters change with it. Their
  // changes are left out.
  const rebuilt = changes.some((change) => change.path[0] !== 'params' && isOfPiece(change));
  const told = changes.filter(
    (change) =>
      !(
        rebuilt &&
        change.path[0] === 'params' &&
        (change.before === null || change.after === null)
      ),
  );
  const each = told.map((change) => ({
    ...textOf(change, schema, defs),
    first: isOfPiece(change),
  }));
  const ordered = [...each.filter((c) => c.first), ...each.filter((c) => !c.first)];
  const count = (piece: string) => ordered.filter((c) => !c.first && c.piece === piece).length;
  const short = ordered.map((c) =>
    !c.first && count(c.piece) > OPTIONS_CAP ? `${c.piece}: ${count(c.piece)} changes` : c.text,
  );
  return { short: [...new Set(short)], all: ordered.map((c) => c.text) };
}

// Whether a whole part or option set has changed: it was added, was removed, or has another type
function isOfPiece({ path, before, after }: Change): boolean {
  if (path[0] === 'params') return false;
  return (
    path.at(-1) === 'type' ||
    (before === null && isObject(after)) ||
    (after === null && isObject(before))
  );
}

// The text of a change, and the part that has changed
function textOf(change: Change, schema: Schema, defs: Defs): { piece: string; text: string } {
  const { path, before, after } = change;
  if (path[0] === 'params' && path[1] === 'properties' && path.length > 2)
    return propertyText(path.slice(2), before, after);
  const { words, nodes } = walked(change, schema, defs);
  const label = words.join(' ');
  const piece = words.slice(0, -1).join(' ') || label;
  if (path.at(-1) === 'type')
    return {
      piece: label,
      text: `${label}: ${typeTitle(nodes, before, defs)} → ${typeTitle(nodes, after, defs)}`,
    };
  if (isOfPiece(change)) {
    const options = (after ?? before) as { type?: unknown };
    const type = options.type === undefined ? '' : ` (${typeTitle(nodes, options.type, defs)})`;
    return { piece: label, text: `${after === null ? '−' : '+'} ${label}${type}` };
  }
  return {
    piece,
    text: `${label}: ${fromTo(valueText(before, nodes, defs), valueText(after, nodes, defs))}`,
  };
}

// The path of a change in words, and the nodes of the schema at its end. If the type has changed,
// these are the nodes of the part.
function walked(
  { path, owners }: Change,
  schema: Schema,
  defs: Defs,
): { words: string[]; nodes: Schema[] } {
  const words: string[] = [];
  let nodes = [schema];
  let unnamed = '';
  path.forEach((key, i) => {
    if (key === 'type' && i === path.length - 1) return;
    const of = nodes
      .flatMap((node) => leavesOf(node, defs))
      .filter((node) => owners[i] === null || typeOf(node) === owners[i]);
    // The key is a position in a list, or the name of an item
    const lists = of.filter((node) => isObject(node.items));
    const options = of.flatMap((node): Schema[] =>
      key in propertiesOf(node) ? [propertiesOf(node)[key]] : [],
    );
    const list = i > 0 ? String(path[i - 1]) : '';
    if (options.length === 0 && (lists.length > 0 || typeof key === 'number')) {
      nodes = lists.map((node) => node.items as Schema);
      if (typeof key === 'string') {
        // The name of the item says more than the name of the list, e.g. 'mass'
        if (!(list in PIECES)) words.pop();
        words.push(key);
      } else if (list === 'observations' || list === 'datasets')
        words.push(key > 0 ? `${PIECES[list]} ${key + 1}` : PIECES[list]);
      else unnamed = PIECES[list] ?? unnamed;
      return;
    }
    nodes =
      options.length > 0
        ? options
        : of.flatMap((node) =>
            isObject(node.additionalProperties) ? [node.additionalProperties] : [],
          );
    if (!PLAIN.has(String(key)) && !(String(key) in PIECES))
      words.push(inSentence(optionTitle(options[0], String(key))));
  });
  return { words: words.length > 0 ? words : [unnamed || String(path.at(-1))], nodes };
}

// The nodes that a node of the schema can stand for: its choices, or the members of its family.
// References are followed.
function leavesOf(node: Schema, defs: Defs): Schema[] {
  const resolved = resolveRef(node, defs);
  if (Array.isArray(resolved.anyOf))
    return (resolved.anyOf as Schema[]).flatMap((choice) => leavesOf(choice, defs));
  const members = membersOf(resolved, defs);
  return members.length > 0 ? members : [resolved];
}

// The title of a type, among the nodes of the schema
function typeTitle(nodes: Schema[], type: unknown, defs: Defs): string {
  const member = nodes
    .flatMap((node) => leavesOf(node, defs))
    .find((node) => typeOf(node) === type);
  return optionTitle(member, String(type));
}

// The change of a property of a parameter, of one of its elements, or of one of its numbers, e.g.
// the minimum
function propertyText(
  path: Change['path'],
  before: unknown,
  after: unknown,
): { piece: string; text: string } {
  const [name, ...rest] = path.map(String);
  const element = /^\d+$/.test(rest[0] ?? '') ? `${name}[${rest.shift()}]` : name;
  const label = [element, ...rest].join(' ');
  if (rest.length > 0)
    return { piece: name, text: `${label}: ${fromTo(plainText(before), plainText(after))}` };
  const [was, is] = [settingText(before), settingText(after)];
  return {
    piece: name,
    text: `${label}: ${was === is ? fromTo(plainText(before), plainText(after)) : `${was} → ${is}`}`,
  };
}

// How a property sets its parameter; null means that it is not set
function settingText(property: unknown): string {
  if (property === null) return 'not set';
  if (Array.isArray(property)) {
    const settings = new Set(property.map(settingText));
    return settings.size === 1 ? [...settings][0] : 'mixed';
  }
  if (typeof property === 'string') return 'tied';
  if (!isObject(property)) return 'fixed';
  return 'solve' in property ? 'solved' : 'free';
}

// The value of an option as text. If the value is not given, it is the default. The result is null
// if the value is too long for a text.
function valueText(value: unknown, nodes: Schema[], defs: Defs): string | null {
  const given = value ?? nodes[0]?.default ?? null;
  const choice = nodes
    .flatMap((node) => [node, ...leavesOf(node, defs)])
    .flatMap((node) => choicesOf(node) ?? [])
    .find((c) => c.value === given);
  if (choice) return choice.title;
  const file =
    typeof given === 'string' &&
    nodes.some((node) => leavesOf(node, defs).some((leaf) => leaf.format === 'path'));
  return file ? (given.split('/').pop() ?? given) : plainText(given);
}

// A value as text; null if it is too long
export function plainText(value: unknown): string | null {
  if (value === null || value === undefined) return 'none';
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  if (typeof value === 'number') return significant(value, 6);
  if (typeof value === 'string') return value;
  if (
    !Array.isArray(value) ||
    value.length > LIST_CAP ||
    value.some((item) => typeof item === 'object')
  )
    return null;
  return value.map(plainText).join(', ');
}

// A list with more values than this is too long for a text
const LIST_CAP = 3;

function fromTo(before: string | null, after: string | null): string {
  return before === null || after === null || before === after ? 'changed' : `${before} → ${after}`;
}
