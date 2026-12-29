// The options of a piece (e.g. an observation, a galaxy, a lens) as rows
// of its sheet (see ui/field/fields), each by its schema (that of the
// library): a name of a block of the project or of a part of the piece
// (a choice of them, see NamePicker), a choice in a menu, a switch, a
// number (typed; set once it is a valid one, as the schema bounds it),
// a pair of numbers of the sky (x and y side by side, linked or not),
// or a few values (a box each, e.g. one for each axis; see AxesInput),
// a list of numbers (typed, e.g. '2 × 2 × 1'), a quantity (its number
// in the box, its unit a menu after the title), a text, a choice or a
// value of its own (e.g. an extent that spans the galaxies, or a
// number), a group of options (e.g. the depth axis: its rows,
// indented), a typed item (its type a menu, its options rows under it)
// or a list of them, or, of any other form (e.g. regions, a table), the
// row that the form of the schema makes of it (see SchemaForm). Each
// row is the home of the problems of its path (see Problems), its title
// the library's, and what it is in its tooltip. An option set to its
// default is left out of the configuration.
import { useEffect, useState, type ReactNode } from 'react';
import {
  choicesOf,
  formsOf,
  isObject,
  membersOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  resolve,
  retyped,
  typeOf,
  typesOf,
  withinBounds,
  type Defs,
  type Options,
  type Schema,
} from '@/entities/library/schema';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { Caret } from '@/shared/ui/button/buttons';
import { ChoiceBox, ListInput, NumberInput, Row, TextBox } from '@/shared/ui/field/fields';
import { UnitMenu, useQuantity } from '@/shared/ui/field/Quantity';
import { DropMenu } from '@/shared/ui/overlay/overlays';
import { ProblemField } from '@/shared/ui/state/Problems';
import { FileBox, SchemaOption } from './SchemaForm';

// What the rows of options share: the schema, the project (the files of a
// form are its own), its blocks by folder and how one opens
export interface RowsContext {
  defs: Defs;
  project: string;
  blocks: Record<string, string[]>;
  openBlock?: (folder: string, name: string) => void;
  // The names of the parts of the piece that its options can name, by
  // what they name (e.g. the components of a galaxy, which a disk
  // follows; see the library's config_references)
  parts?: Record<string, string[]>;
  // What a number left at none reads as (by default 'none'; e.g. 'auto'
  // of the options of a galaxy, which the library then works out)
  none?: string;
  // The options of the piece (by name) that the data of a fit give while
  // they are not: what is empty of them says so, not what it is by default
  fromData?: string[];
  // The units a quantity starts in while none is given, before the first
  // it takes (e.g. that of the channels of the observation, km/s)
  units?: string[];
}

// What an option that the data of a fit give reads as (see RowsContext),
// and the shapes whose box says it, as wide as its column (of the others,
// the line under the title)
export const FROM_DATA = 'From the data';
const SAYS_FROM_DATA: Shape[] = [
  'choice',
  'switch',
  'integer',
  'number',
  'pair',
  'values',
  'numbers',
  'quantity',
];

// The pairs of the sky whose x and y a row links (one value typed sets
// both): the number and the size of pixels, a field of view; not those of
// two coordinates (a reference pixel, RA and Dec)
const LINKED_PAIRS = ['size', 'step', 'fov'];

// The form of an option, as its row shows it
type Shape =
  | 'choice'
  | 'switch'
  | 'integer'
  | 'number'
  | 'pair'
  | 'values'
  | 'numbers'
  | 'names'
  | 'quantity'
  | 'measure'
  | 'file'
  | 'text'
  | 'choiceValue'
  | 'record'
  | 'records'
  | 'typed'
  | 'typedList'
  | 'form';

// The alternatives of a node of the schema, but none (null), its
// references followed, nested choices flattened
function alternatives(node: Schema, defs: Defs): Schema[] {
  const resolved = resolve(node, defs);
  const any = (resolved.anyOf ?? null) as Schema[] | null;
  if (any) return any.flatMap((each) => alternatives(each, defs));
  return resolved.type === 'null' ? [] : [resolved];
}

// The alternatives of a node as written, but none (null): its references
// kept (e.g. to a family, whose name a typed item needs)
function written(node: Schema): Schema[] {
  const any = (node.anyOf ?? null) as Schema[] | null;
  if (any) return any.flatMap(written);
  return node.type === 'null' ? [] : [node];
}

// The family of the schema a node refers to (a choice of types, each of
// its options: e.g. a weight function), or of the items of a list of
// them; else null
function familyOf(node: Schema, defs: Defs): string | null {
  const target = node.type === 'array' && isObject(node.items) ? (node.items as Schema) : node;
  if (typeof target.$ref !== 'string') return null;
  const name = target.$ref.replace('#/$defs/', '');
  return defs[name] && membersOf(defs[name], defs).some((m) => typeOf(m) !== undefined)
    ? name
    : null;
}

// The named choices of an option beside the items of a family, if any
// (e.g. 'instrument', the PSF of the instrument, of a correlation)
function namedOf(node: Schema): { value: unknown; title: string }[] {
  return written(node).flatMap((n) => choicesOf(n) ?? []);
}

// The node of an option without its null (that of its one alternative,
// else a choice of them)
export function bareNode(node: Schema, defs: Defs): Schema {
  const all = alternatives(node, defs);
  return all.length === 1
    ? { ...all[0], ...pick(node, ['title', 'description', 'unit', 'default']) }
    : { ...node, anyOf: all };
}

// (a number, or of types of which one is a number: e.g. a level that can be
// a map, a number while it is one)
const isNumeric = (node: Schema) =>
  node.type === 'number' ||
  node.type === 'integer' ||
  (Array.isArray(node.type) && node.type.includes('number'));
const isNumbers = (node: Schema) =>
  node.type === 'array' && isObject(node.items) && isNumeric(node.items as Schema);
// (the number of values of a list of numbers of a given length, else
// null)
const lengthOf = (node: Schema) =>
  typeof node.minItems === 'number' && node.minItems === node.maxItems ? node.minItems : null;

// (a group of options: an object of options, not of a type of a family)
const isRecord = (node: Schema) =>
  node.type === 'object' && isObject(node.properties) && typeOf(node) === undefined;

// The group of options of a list of them (and maybe one alone) that the
// alternatives of an option are, if they are: e.g. the exposures of a
// slitless spectrograph
function recordsOf(all: Schema[], defs: Defs): Schema | undefined {
  const listed = all.find((n) => n.type === 'array' && isObject(n.items));
  const record = listed ? resolve(listed.items as Schema, defs) : undefined;
  if (!record || !isRecord(record)) return undefined;
  return all.every(
    (n) => n === listed || (isRecord(n) && JSON.stringify(n) === JSON.stringify(record)),
  )
    ? record
    : undefined;
}

// (an object of a value, or values, and their unit, of any unit: e.g. a
// quantity of astropy)
const isMeasure = (node: Schema) =>
  node.type === 'object' &&
  isObject(node.properties) &&
  Object.keys(node.properties).sort().join() === 'unit,value';

// The shape of an option of its node, as its value is (e.g. a number that
// can be a table along the spectral axis is a number while it is one)
function shapeOf(node: Schema, defs: Defs, value: unknown): Shape {
  const all = alternatives(node, defs);
  if (all.length === 0) return 'form';
  if (choicesOf(all.length === 1 ? all[0] : { oneOf: all })) return 'choice';
  // (a typed item, or a list of them, of a family: e.g. weight functions;
  // or one of named choices beside its types: e.g. a correlation by a PSF,
  // or by that of the instrument)
  const raw = written(node);
  const parts = raw.filter((n) => !choicesOf(n));
  const families = parts.map((n) => familyOf(n, defs));
  if (families.length && families.every((f) => f !== null && f === families[0])) {
    const listed = parts.some((n) => n.type === 'array');
    const named = namedOf(node).some((choice) => choice.value === value);
    if (
      listed &&
      (value === undefined || value === null || isObject(value) || Array.isArray(value))
    )
      return 'typedList';
    if (!listed && (value === undefined || value === null || isObject(value) || named))
      return 'typed';
  }
  // (a group of options, or a list of them: e.g. the exposures of a
  // slitless spectrograph)
  if (
    recordsOf(all, defs) &&
    (value === undefined || value === null || isObject(value) || Array.isArray(value))
  )
    return 'records';
  // (a value, or values, and their unit: e.g. the radii of profiles)
  if (
    all.length === 1 &&
    isMeasure(all[0]) &&
    (value === undefined || value === null || isObject(value))
  )
    return 'measure';
  // (a group of options: e.g. the depth axis)
  if (
    all.length === 1 &&
    all[0].type === 'object' &&
    isObject(all[0].properties) &&
    (value === undefined || value === null || isObject(value))
  )
    return 'record';
  // (a choice, or a value of its own: e.g. an extent that spans the
  // galaxies, or a number)
  const choiceNodes = all.filter((n) => choicesOf(n));
  const others = all.filter((n) => !choicesOf(n));
  if (
    choiceNodes.length === 1 &&
    others.length === 1 &&
    (isNumeric(others[0]) || isNumbers(others[0]))
  )
    return 'choiceValue';
  const numeric = all.filter(isNumeric);
  if (numeric.length && all.some(isNumbers) && all.every((n) => isNumeric(n) || isNumbers(n))) {
    const numbers =
      value === undefined ||
      value === null ||
      typeof value === 'number' ||
      (Array.isArray(value) && value.every((v) => typeof v === 'number'));
    if (!numbers) return 'form';
    // (one value, or a list of one: of a grid of one axis, e.g. along a
    // slit, a number)
    if (all.filter(isNumbers).every((n) => n.maxItems === 1))
      return numeric.every((n) => n.type === 'integer') ? 'integer' : 'number';
    return 'pair';
  }
  if (numeric.length) {
    if (value !== undefined && value !== null && typeof value !== 'number') return 'form';
    return numeric.every((n) => n.type === 'integer') ? 'integer' : 'number';
  }
  // (a list of numbers of a few values, e.g. one for each axis: a box
  // each; else typed)
  if (all.length === 1 && isNumbers(all[0])) {
    const count = lengthOf(all[0]);
    return count !== null && count >= 2 && count <= 4 ? 'values' : 'numbers';
  }
  if (
    all.length === 1 &&
    all[0].type === 'array' &&
    isObject(all[0].items) &&
    (all[0].items as Schema).type === 'string'
  )
    return 'names';
  if (all.length === 1 && all[0].type === 'boolean') return 'switch';
  // (a text, or a quantity, that can be given otherwise too: e.g. a band
  // by its name or in full, a width that can be a table): as text while
  // it is one
  const texts = all.filter((n) => n.type === 'string');
  if (texts.length === 1 && (value === undefined || value === null || typeof value === 'string')) {
    return texts[0].format === 'quantity'
      ? 'quantity'
      : texts[0].format === 'path'
        ? 'file'
        : texts[0].format === undefined
          ? 'text'
          : 'form';
  }
  return 'form';
}

// An option as a row (see the module): its node, its value (undefined:
// none, its default), what sets it (undefined: removed), the path of its
// problems, and what is said under its title (e.g. what it makes: '684″
// across'; kept as a line while it can be, so that the row keeps its
// height as it comes and goes: hold)
export function OptionRow({
  ctx,
  name,
  node,
  value,
  onChange,
  path,
  title,
  sub,
  hold = false,
  label,
  choices,
  none = 'all',
}: {
  ctx: RowsContext;
  name: string;
  node: Schema;
  value: unknown;
  onChange: (value: unknown) => void;
  path: (string | number)[];
  title?: string;
  sub?: ReactNode;
  hold?: boolean;
  // (its name in the list of problems; by default its title)
  label?: string;
  // (of names: those to choose from, else typed; and what none means)
  choices?: string[];
  none?: string;
}) {
  const { defs } = ctx;
  const shape = shapeOf(node, defs, value);
  const all = alternatives(node, defs);
  const heading = title ?? optionTitle(node, name);
  const about = optionAbout(node, name);
  const unit =
    typeof node.unit === 'string'
      ? node.unit
      : (all.find((n) => typeof n.unit === 'string')?.unit as string | undefined);
  const shownUnit = unit ? unitText(unit) : '';
  const fallback = node.default ?? all.find((n) => n.default !== undefined)?.default;
  // (what is done without the option, where 'none' would not say it: see
  // the library's config_unset)
  const unset = typeof node.unset === 'string' ? node.unset : undefined;
  const from =
    (value === undefined || value === null) && ctx.fromData?.includes(String(path[0]))
      ? FROM_DATA
      : undefined;
  const line = from
    ? SAYS_FROM_DATA.includes(shape)
      ? undefined
      : from
    : (sub ??
      (unset ? (value === undefined || value === null ? unset : ' ') : hold ? ' ' : undefined));
  const row = (box: ReactNode) => (
    <ProblemField path={path} label={label ?? heading}>
      <Row title={heading} titleProps={{ title: about }} unit={shownUnit} sub={line} box={box} />
    </ProblemField>
  );
  // (a name of a block of the project, e.g. the galaxy whose mass a piece
  // of a lens is, or of parts of the piece, e.g. the components that a
  // disk follows: a choice of them)
  const folder = typeof node.references === 'string' ? node.references : undefined;
  const parts = folder === undefined ? undefined : ctx.parts?.[folder];
  const named = parts ?? (folder === undefined ? undefined : ctx.blocks[folder]);
  if (named) {
    return row(
      <NamePicker
        label={heading}
        node={node}
        names={named}
        value={value}
        empty={parts ? undefined : `The project has no ${folder}`}
        onChange={onChange}
      />,
    );
  }
  if (shape === 'choice') {
    const choices = choicesOf(all.length === 1 ? all[0] : { oneOf: all }) ?? [];
    const current = choices.find((c) => c.value === value);
    const byDefault = choices.find((c) => c.value === fallback);
    const isUnset = value === undefined || value === null;
    const text = current
      ? current.title
      : isUnset
        ? (from ?? (byDefault ? byDefault.title : 'By default'))
        : String(value);
    return row(
      <ChoiceBox
        label={heading}
        text={<span data-default={current ? undefined : true}>{text}</span>}
        title={about}
        entries={[
          // (none given: its default is the one marked, if it is one of them)
          ...((!isUnset || from || !byDefault) && !required(node)
            ? [
                {
                  label: from ?? (byDefault ? `By default (${byDefault.title})` : 'By default'),
                  current: isUnset,
                  onClick: () => onChange(undefined),
                },
              ]
            : []),
          ...choices.map((c) => ({
            label: c.title,
            current: c.value === (isUnset && !from ? fallback : value),
            onClick: () => onChange(c.value === fallback ? undefined : c.value),
          })),
        ]}
      />,
    );
  }
  if (shape === 'switch') {
    const on = value === undefined || value === null ? fallback === true : value === true;
    return row(
      <ChoiceBox
        label={heading}
        text={
          <span data-default={value === undefined || value === null || undefined}>
            {from ?? (on ? 'On' : 'Off')}
          </span>
        }
        title={about}
        entries={[
          {
            label: 'Off',
            current: !on,
            onClick: () =>
              onChange(
                fallback === false || fallback === undefined || fallback === null
                  ? undefined
                  : false,
              ),
          },
          {
            label: 'On',
            current: on,
            onClick: () => onChange(fallback === true ? undefined : true),
          },
        ]}
      />,
    );
  }
  if (shape === 'integer' || shape === 'number') {
    return row(
      <NumberInput
        value={
          typeof value === 'number'
            ? value
            : Array.isArray(value) && typeof value[0] === 'number'
              ? value[0]
              : undefined
        }
        label={heading}
        placeholder={
          from ??
          (typeof fallback === 'number'
            ? String(fallback)
            : required(node)
              ? 'required'
              : unset
                ? 'auto'
                : (ctx.none ?? 'none'))
        }
        valid={(v) => withinBounds(v, all.filter(isNumeric))}
        className={from && 'sh-text'}
        onChange={(v) => onChange(v === fallback ? undefined : v)}
        onClear={() => onChange(undefined)}
      />,
    );
  }
  if (shape === 'pair' || shape === 'values' || shape === 'numbers') {
    const items = all.filter(isNumbers).map((n) => n.items as Schema);
    const valid = (v: number) => withinBounds(v, [...all.filter(isNumeric), ...items]);
    if (shape === 'pair')
      return row(
        <AxesInput
          value={value}
          fallback={fallback}
          from={from}
          count={2}
          label={heading}
          linkable={LINKED_PAIRS.includes(name)}
          valid={valid}
          onChange={onChange}
        />,
      );
    if (shape === 'values')
      return row(
        <AxesInput
          value={value}
          fallback={fallback}
          from={from}
          count={lengthOf(all[0]) ?? 2}
          label={heading}
          linkable={false}
          valid={valid}
          onChange={onChange}
        />,
      );
    // (a list of long numbers, across the unit too)
    return row(
      <ListInput
        value={value}
        label={heading}
        none={from ?? ctx.none}
        valid={valid}
        onChange={onChange}
      />,
    );
  }
  if (shape === 'names') {
    const names = Array.isArray(value) ? value.map(String) : [];
    const text = names.length ? names.join(', ') : none;
    if (choices) {
      const toggled = (name: string) =>
        names.includes(name) ? names.filter((n) => n !== name) : [...names, name];
      return row(
        <ChoiceBox
          label={heading}
          text={<span data-default={names.length ? undefined : true}>{text}</span>}
          title={about}
          entries={[
            {
              label: `All (${none})`,
              current: names.length === 0,
              onClick: () => onChange(undefined),
            },
            ...[...new Set([...choices, ...names])].map((name) => ({
              label: name,
              current: names.includes(name),
              onClick: () => onChange(toggled(name).length ? toggled(name) : undefined),
            })),
          ]}
        />,
      );
    }
    return row(
      <TextBox
        value={names.join(', ')}
        label={heading}
        placeholder={none}
        onChange={(typed) => onChange(namesOf(typed))}
      />,
    );
  }
  if (shape === 'quantity') {
    const kinds = all.find((n) => isObject(n.unitKinds))?.unitKinds as
      Record<string, string[]> | undefined;
    return (
      <QuantityRow
        text={typeof value === 'string' ? value : undefined}
        kinds={kinds ?? {}}
        preferred={ctx.units}
        heading={heading}
        about={about}
        line={line}
        from={from}
        label={label ?? heading}
        path={path}
        onChange={onChange}
      />
    );
  }
  if (shape === 'measure') {
    const given = isObject(value) ? value : {};
    const unitGiven = typeof given.unit === 'string' ? given.unit : '';
    const set = (values: unknown, unit: string) => {
      const next = {
        ...(values === undefined ? {} : { value: values }),
        ...(unit === '' ? {} : { unit }),
      };
      onChange(Object.keys(next).length ? next : undefined);
    };
    return row(
      <span className="ob-measure">
        <ListInput
          value={given.value}
          label={heading}
          valid={Number.isFinite}
          onChange={(v) => set(v, unitGiven)}
        />
        <TextBox
          value={unitGiven}
          label={`The unit of ${heading.toLowerCase()}`}
          placeholder="unit"
          narrow
          onChange={(u) => set(given.value, u)}
        />
      </span>,
    );
  }
  if (shape === 'choiceValue') {
    return (
      <ChoiceValueRow
        name={name}
        node={node}
        all={all}
        heading={heading}
        about={about}
        line={line}
        label={label ?? heading}
        path={path}
        value={value}
        fallback={fallback}
        onChange={onChange}
      />
    );
  }
  if (shape === 'record') {
    const record = all[0];
    // (a group of one option is that option, of its title: e.g. a UV
    // coverage of its file)
    const keys = Object.keys(propertiesOf(record));
    if (keys.length === 1) {
      const [key] = keys;
      const given = isObject(value) ? value : {};
      return (
        <OptionRow
          ctx={ctx}
          name={key}
          node={propertiesOf(record)[key]}
          value={given[key]}
          path={[...path, key]}
          title={heading}
          sub={sub}
          hold={hold}
          label={label ?? heading}
          onChange={(next) => onChange(next === undefined ? undefined : { ...given, [key]: next })}
        />
      );
    }
    return (
      <ProblemField path={path} label={label ?? heading}>
        <GroupHead heading={heading} about={about} line={line} />
        <div className="ob-group">
          <OptionRows
            ctx={ctx}
            node={record}
            keys={Object.keys(propertiesOf(record))}
            value={isObject(value) ? value : {}}
            path={path}
            onChange={(next) => onChange(Object.keys(next).length ? next : undefined)}
          />
        </div>
      </ProblemField>
    );
  }
  if (shape === 'records') {
    const record = recordsOf(all, defs)!;
    const items = Array.isArray(value) ? value : isObject(value) ? [value] : [];
    const set = (next: unknown[]) => onChange(next.length ? next : undefined);
    return (
      <ProblemField path={path} label={label ?? heading}>
        <GroupHead heading={heading} about={about} line={line} />
        <div className="ob-group">
          {items.map((item, i) => (
            <RecordItem
              key={i}
              ctx={ctx}
              record={record}
              heading={`${i + 1}`}
              label={`${heading} ${i + 1}`}
              path={Array.isArray(value) ? [...path, i] : path}
              value={isObject(item) ? item : {}}
              onChange={(next) => set(items.map((x, k) => (k === i ? next : x)))}
              onRemove={() => set(items.filter((_, k) => k !== i))}
            />
          ))}
          <button type="button" className="ob-add" onClick={() => set([...items, {}])}>
            + Add one
          </button>
        </div>
      </ProblemField>
    );
  }
  if (shape === 'typed') {
    const part = written(node).find((n) => !choicesOf(n))!;
    return (
      <TypedRows
        ctx={ctx}
        family={familyOf(part, defs)!}
        named={namedOf(node)}
        heading={heading}
        about={about}
        line={line}
        label={label ?? heading}
        path={path}
        value={value}
        optional={!required(node)}
        onChange={onChange}
      />
    );
  }
  if (shape === 'typedList') {
    const family = familyOf(written(node)[0], defs)!;
    const items = Array.isArray(value) ? value : isObject(value) ? [value] : [];
    const types = typesOf(defs, family);
    const set = (next: unknown[]) => onChange(next.length ? next : undefined);
    return (
      <ProblemField path={path} label={label ?? heading}>
        <GroupHead heading={heading} about={about} line={line} />
        <div className="ob-group">
          {items.map((item, i) => (
            <TypedRows
              key={i}
              ctx={ctx}
              family={family}
              heading={`${i + 1}`}
              label={`${heading} ${i + 1}`}
              path={[...path, i]}
              value={item}
              optional={false}
              onChange={(next) => set(items.map((x, k) => (k === i ? next : x)))}
              onRemove={() => set(items.filter((_, k) => k !== i))}
            />
          ))}
          {types.length > 0 && (
            <button
              type="button"
              className="ob-add"
              onClick={() => set([...items, retyped(defs, family, {}, types[0].value)])}
            >
              + Add one
            </button>
          )}
        </div>
      </ProblemField>
    );
  }
  if (shape === 'file') {
    return row(<FileBox project={ctx.project} value={value} onChange={onChange} />);
  }
  if (shape === 'text') {
    return row(
      <TextBox
        value={typeof value === 'string' ? value : ''}
        label={heading}
        placeholder={typeof fallback === 'string' ? fallback : 'none'}
        onChange={(text) => onChange(text === '' ? undefined : text)}
      />,
    );
  }
  // (any other form: the schema's own)
  return (
    <ProblemField path={path} label={label ?? heading}>
      <SchemaOption
        defs={defs}
        name={name}
        node={node}
        title={heading}
        sub={line}
        project={ctx.project}
        value={value}
        onChange={onChange}
        blocks={ctx.blocks}
        openBlock={ctx.openBlock}
      />
    </ProblemField>
  );
}

// An option of a quantity (see Quantity): its number in the box, its unit
// a menu after the title
function QuantityRow({
  text,
  kinds,
  preferred,
  heading,
  about,
  line,
  from,
  label,
  path,
  onChange,
}: {
  text: string | undefined;
  kinds: Record<string, string[]>;
  preferred?: string[];
  heading: string;
  about?: string;
  line?: ReactNode;
  // (what gives it while it is not given, see FROM_DATA)
  from?: string;
  label: string;
  path: (string | number)[];
  onChange: (value: unknown) => void;
}) {
  const { number, unit, setNumber, setUnit } = useQuantity(text, kinds, onChange, preferred);
  return (
    <ProblemField path={path} label={label}>
      <Row
        title={heading}
        titleProps={{ title: about }}
        unit={
          <UnitMenu
            label={`The unit of ${heading.toLowerCase()}`}
            unit={unit}
            kinds={kinds}
            onChange={setUnit}
          />
        }
        sub={line}
        box={
          <NumberInput
            value={number}
            label={heading}
            placeholder={from ?? 'none'}
            valid={Number.isFinite}
            className={from && 'sh-text'}
            onChange={setNumber}
            onClear={() => setNumber(undefined)}
          />
        }
      />
    </ProblemField>
  );
}

// The rows of options of an object (e.g. the PSF of an instrument): each
// of its keys given, of its schema
export function OptionRows({
  ctx,
  node,
  keys,
  value,
  onChange,
  path,
  subs = {},
}: {
  ctx: RowsContext;
  // The schema of the object (its properties)
  node: Schema;
  keys: string[];
  value: Options;
  onChange: (value: Options) => void;
  path: (string | number)[];
  subs?: Record<string, ReactNode>;
}) {
  const properties = (resolve(node, ctx.defs).properties ?? {}) as Record<string, Schema>;
  return (
    <>
      {keys
        .filter((key) => key in properties)
        .map((key) => (
          <OptionRow
            key={key}
            ctx={ctx}
            name={key}
            node={properties[key]}
            value={value[key]}
            path={[...path, key]}
            sub={subs[key]}
            hold={key in subs}
            onChange={(next) => {
              const { [key]: _, ...rest } = value;
              onChange(next === undefined ? rest : { ...rest, [key]: next });
            }}
          />
        ))}
    </>
  );
}

// An option that gives names (of blocks of the project, or of parts of
// the piece; see RowsContext), one or several as its schema takes them: a
// menu of those it can give, each chosen (of one) or in or out (of
// several); what none is, if it can be none (e.g. "The disks that follow
// it", by default), and what the menu says if there are none to give
// (empty); a name given that is not among them is kept (in the menu, as
// missing). One name of an option that takes one or a list is given
// alone.
export function NamePicker({
  label,
  node,
  names,
  value,
  none = 'None',
  empty = 'None to name',
  onChange,
}: {
  label: string;
  node: Schema;
  names: string[];
  value: unknown;
  none?: string;
  empty?: string;
  onChange: (value: unknown) => void;
}) {
  const branches = (node.anyOf as Schema[] | undefined) ?? [node];
  const one = branches.some((b) => b.type === 'string');
  const many = branches.some((b) => b.type === 'array');
  const chosen =
    typeof value === 'string'
      ? [value]
      : Array.isArray(value)
        ? value.filter((name): name is string => typeof name === 'string')
        : [];
  const set = (next: string[]) =>
    onChange(next.length === 0 ? undefined : one && next.length === 1 ? next[0] : next);
  const shown = (name: string) => (names.includes(name) ? name : `${name} (missing)`);
  const text =
    chosen.length > 0
      ? chosen.join(', ')
      : one && !many && node.default === undefined
        ? 'None'
        : none;
  return (
    <ChoiceBox
      label={label}
      text={<span data-default={chosen.length === 0 || undefined}>{text}</span>}
      title={text}
      entries={[
        // (none, if it can be: an option of one name required cannot)
        ...(many || node.default !== undefined
          ? [{ label: none, current: chosen.length === 0, onClick: () => set([]) }]
          : []),
        ...[...names, ...chosen.filter((name) => !names.includes(name))].map((name) => ({
          label: shown(name),
          current: chosen.includes(name),
          onClick: () =>
            set(
              many
                ? chosen.includes(name)
                  ? chosen.filter((n) => n !== name)
                  : [...chosen, name]
                : [name],
            ),
        })),
        ...(names.length === 0 && chosen.length === 0
          ? [{ label: empty, onClick: () => {}, disabled: true }]
          : []),
      ]}
    />
  );
}

// The values of an option of one for each of a few axes, side by side: a
// pair of the sky (x and y; e.g. its pixels: one number stands for both),
// or a list of a given length (count; e.g. an oversampling for each axis
// of a cube). Between the two of a pair that can be (linkable), the link
// that ties them: linked, one typed sets both, and a click sets them
// apart; apart, each is its own, and a click links them (y takes x). It
// opens linked if they are equal or none is given, and is set apart when
// they come to differ (e.g. copied from a dataset); the link is not
// saved. Each is set as it is left. A value typed while none is given is
// that of every box; a box cleared takes its default, and clears the
// option if it has none, or if all are then at theirs. While what gives
// it is not the option (from: e.g. the data of a fit), the first box
// alone, which says so
function AxesInput({
  value,
  fallback,
  from,
  count,
  label,
  linkable,
  valid,
  onChange,
}: {
  value: unknown;
  fallback?: unknown;
  from?: string;
  count: number;
  label: string;
  linkable: boolean;
  valid: (value: number) => boolean;
  onChange: (value: unknown) => void;
}) {
  const values = Array.isArray(value) ? value : Array.from({ length: count }, () => value);
  const at = (k: number) => (typeof values[k] === 'number' ? (values[k] as number) : undefined);
  // (the default of each box, if the option has one: e.g. 1)
  const defaults = Array.isArray(fallback)
    ? fallback
    : Array.from({ length: count }, () => fallback);
  const byDefault = (k: number) =>
    typeof defaults[k] === 'number' ? (defaults[k] as number) : undefined;
  const equal = at(0) === at(1);
  const [linked, setLinked] = useState(equal);
  useEffect(() => {
    if (!equal) setLinked(false);
  }, [equal]);
  const tied = linkable && count === 2 && linked;
  const set = (k: number, v: number) =>
    onChange(
      Array.from({ length: count }, (_, i) => (i === k || tied ? v : (at(i) ?? byDefault(i) ?? v))),
    );
  const clear = (k: number) => {
    if (value == null) return;
    const rest = Array.from({ length: count }, (_, i) => (i === k || tied ? byDefault(i) : at(i)));
    onChange(
      rest.includes(undefined) || rest.every((v, i) => v === byDefault(i)) ? undefined : rest,
    );
  };
  const link = () => {
    const x = at(0);
    setLinked(!linked);
    if (!linked && x !== undefined && at(1) !== x) onChange([x, x]);
  };
  const axis = (k: number) => (count === 2 ? ['x', 'y'][k] : `axis ${k + 1}`);
  const box = (k: number) => (
    <NumberInput
      key={k}
      value={at(k)}
      label={`${label}: ${axis(k)}`}
      placeholder={
        from ??
        (typeof byDefault(k) === 'number'
          ? significant(byDefault(k) as number, 6)
          : byDefault(k) !== undefined
            ? String(byDefault(k))
            : 'none')
      }
      valid={valid}
      settled
      onChange={(v) => set(k, v)}
      onClear={() => clear(k)}
    />
  );
  if (count !== 2) {
    return (
      <span className="sh-pair" data-count={count} data-from={from}>
        {Array.from({ length: count }, (_, k) => box(k))}
      </span>
    );
  }
  return (
    <span className="sh-pair" data-from={from}>
      {box(0)}
      {linkable ? (
        <button
          type="button"
          className="sh-link"
          aria-pressed={tied}
          aria-label={
            tied
              ? `Set the x and y of ${label.toLowerCase()} apart`
              : `Link the x and y of ${label.toLowerCase()}`
          }
          title={
            tied
              ? 'Linked: one value for x and y. Click to set them apart'
              : 'Apart: x and y each its own. Click to link them (y takes x)'
          }
          onClick={link}
        >
          {tied ? (
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M6.6 9.4l2.8-2.8" />
              <path d="M7.3 4.6l1.1-1.1a2.7 2.7 0 013.8 3.8l-1.1 1.1" />
              <path d="M8.7 11.4l-1.1 1.1a2.7 2.7 0 01-3.8-3.8l1.1-1.1" />
            </svg>
          ) : (
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M7.3 4.6l1.1-1.1a2.7 2.7 0 013.8 3.8l-1.1 1.1" />
              <path d="M8.7 11.4l-1.1 1.1a2.7 2.7 0 01-3.8-3.8l1.1-1.1" />
              <path d="M5.2 2.6v1.6M2.6 5.2h1.6M10.8 13.4v-1.6M13.4 10.8h-1.6" />
            </svg>
          )}
        </button>
      ) : (
        <span />
      )}
      {box(1)}
    </span>
  );
}

// The head of a group of options (see OptionRow: a group, a list of typed
// items): its title, and what is said under it
function GroupHead({
  heading,
  about,
  line,
}: {
  heading: string;
  about?: string;
  line?: ReactNode;
}) {
  return (
    <div className="ob-group-head sh-title" title={about}>
      <b>{heading}</b>
      {line && <small>{line}</small>}
    </div>
  );
}

// An option of a choice or a value of its own (e.g. an extent that spans
// the galaxies, or a number): a menu of the choices and "A value of its
// own" while it is a choice; its value in the box, the same menu beside
// it, while it is a value
function ChoiceValueRow({
  name,
  node,
  all,
  heading,
  about,
  line,
  label,
  path,
  value,
  fallback,
  onChange,
}: {
  name: string;
  node: Schema;
  all: Schema[];
  heading: string;
  about?: string;
  line?: ReactNode;
  label: string;
  path: (string | number)[];
  value: unknown;
  fallback: unknown;
  onChange: (value: unknown) => void;
}) {
  const choices = choicesOf(all.find((n) => choicesOf(n))!) ?? [];
  const valueNode = all.find((n) => !choicesOf(n))!;
  const isValue = typeof value === 'number' || Array.isArray(value);
  // (a value of its own asked for, before one is typed)
  const [own, setOwn] = useState(false);
  useEffect(() => {
    if (!isValue && value !== undefined && value !== null) setOwn(false);
  }, [isValue, value]);
  const valued = isValue || own;
  const current = choices.find((c) => c.value === (value ?? fallback));
  const pick = (next: unknown) => {
    setOwn(false);
    onChange(next);
  };
  const entries = [
    // (its default, unless it is one of the choices)
    ...(choices.some((c) => c.value === fallback) || required(node)
      ? []
      : [{ label: 'By default', current: !valued && !current, onClick: () => pick(undefined) }]),
    ...choices.map((c) => ({
      label: c.title,
      current: !valued && c === current,
      onClick: () => pick(c.value === fallback ? undefined : c.value),
    })),
    { label: 'A value of its own', current: valued, onClick: () => setOwn(true) },
  ];
  const unit = typeof node.unit === 'string' ? unitText(node.unit) : '';
  const valid = (v: number) =>
    withinBounds(v, [valueNode, ...(isObject(valueNode.items) ? [valueNode.items as Schema] : [])]);
  const count = lengthOf(valueNode);
  const box = !valued ? (
    <ChoiceBox
      label={heading}
      text={
        <span data-default={value === undefined || value === null || undefined}>
          {current?.title ?? 'By default'}
        </span>
      }
      title={about}
      entries={entries}
    />
  ) : isNumeric(valueNode) ? (
    <NumberInput
      value={typeof value === 'number' ? value : undefined}
      label={heading}
      placeholder="none"
      valid={valid}
      onChange={onChange}
      onClear={() => onChange(undefined)}
    />
  ) : count !== null && count >= 2 && count <= 4 ? (
    <AxesInput
      value={isValue ? value : undefined}
      count={count}
      label={heading}
      linkable={false}
      valid={valid}
      onChange={onChange}
    />
  ) : (
    <ListInput
      value={isValue ? value : undefined}
      label={heading}
      valid={valid}
      onChange={onChange}
    />
  );
  const menu = (
    <DropMenu
      label={`Its ${heading.toLowerCase()}: a choice, or a value of its own`}
      width={260}
      entries={entries}
      target={
        <button
          type="button"
          className="sh-icon"
          title="A choice, or a value of its own"
          aria-label="A choice, or a value of its own"
        >
          <Caret />
        </button>
      }
    />
  );
  return (
    <ProblemField path={path} label={label}>
      <Row
        title={heading}
        titleProps={{ title: about }}
        unit={valued && unit}
        sub={line}
        box={box}
        beside={valued && menu}
        data-option={name}
      />
    </ProblemField>
  );
}

// A typed item of a family (e.g. a weight function): its type, a menu (of
// none too, if it is optional), and its options, rows under it; of a
// list, a button that removes it
function TypedRows({
  ctx,
  family,
  named = [],
  heading,
  about,
  line,
  label,
  path,
  value,
  optional,
  onChange,
  onRemove,
}: {
  ctx: RowsContext;
  family: string;
  // (choices beside its types, by their values: e.g. 'instrument')
  named?: { value: unknown; title: string }[];
  heading: string;
  about?: string;
  line?: ReactNode;
  label: string;
  path: (string | number)[];
  value: unknown;
  optional: boolean;
  onChange: (value: unknown) => void;
  onRemove?: () => void;
}) {
  const own = isObject(value) ? value : null;
  const chosen = named.find((choice) => choice.value === value);
  const types = typesOf(ctx.defs, family);
  const form = own ? formsOf(ctx.defs, family, own).form : undefined;
  const text = own
    ? (types.find((t) => t.value === own.type)?.label ?? String(own.type ?? ''))
    : (chosen?.title ?? 'None');
  return (
    <ProblemField path={path} label={label}>
      <Row
        title={heading}
        titleProps={{ title: about }}
        sub={line}
        box={
          <ChoiceBox
            label={label}
            text={<span data-default={own || chosen ? undefined : true}>{text}</span>}
            title={about}
            entries={[
              ...(optional
                ? [{ label: 'None', current: !own && !chosen, onClick: () => onChange(undefined) }]
                : []),
              ...named.map((choice) => ({
                label: choice.title,
                current: choice === chosen,
                onClick: () => onChange(choice.value),
              })),
              ...types.map((t) => ({
                label: t.label,
                description: t.description,
                current: own?.type === t.value,
                onClick: () => onChange(retyped(ctx.defs, family, own ?? {}, t.value)),
              })),
            ]}
          />
        }
        beside={
          onRemove && (
            <button
              type="button"
              className="sh-icon"
              title="Remove it"
              aria-label={`Remove ${label.toLowerCase()}`}
              onClick={onRemove}
            >
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M4.5 4.5l7 7M11.5 4.5l-7 7" />
              </svg>
            </button>
          )
        }
      />
      {own && form && (
        <div className="ob-group">
          <OptionRows
            ctx={ctx}
            node={form}
            keys={Object.keys(propertiesOf(form)).filter((key) => key !== 'type')}
            value={own}
            path={path}
            onChange={(next) => onChange({ ...next, type: own.type })}
          />
        </div>
      )}
    </ProblemField>
  );
}

// A group of options of a list (e.g. an exposure): its number, what
// removes it, and its options, rows under it
function RecordItem({
  ctx,
  record,
  heading,
  label,
  path,
  value,
  onChange,
  onRemove,
}: {
  ctx: RowsContext;
  record: Schema;
  heading: string;
  label: string;
  path: (string | number)[];
  value: Options;
  onChange: (value: Options) => void;
  onRemove: () => void;
}) {
  return (
    <ProblemField path={path} label={label}>
      <Row
        title={heading}
        beside={
          <button
            type="button"
            className="sh-icon"
            title="Remove it"
            aria-label={`Remove ${label.toLowerCase()}`}
            onClick={onRemove}
          >
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M4.5 4.5l7 7M11.5 4.5l-7 7" />
            </svg>
          </button>
        }
      />
      <div className="ob-group">
        <OptionRows
          ctx={ctx}
          node={record}
          keys={Object.keys(propertiesOf(record))}
          value={value}
          path={path}
          onChange={onChange}
        />
      </div>
    </ProblemField>
  );
}

// A pair as written: one number, if both are the same (a list, of each)
export function pairText(value: unknown): string {
  const show = (v: unknown) => (typeof v === 'number' ? significant(v, 6) : '?');
  if (Array.isArray(value))
    return value.length === 2 && value[0] === value[1]
      ? show(value[0])
      : value.map(show).join(' × ');
  return value === undefined || value === null ? '' : show(value);
}

// Names as typed, apart by commas or spaces (none: undefined)
function namesOf(text: string): string[] | undefined {
  const names = text.split(/[\s,]+/).filter(Boolean);
  return names.length ? names : undefined;
}

function required(node: Schema): boolean {
  return node.default === undefined && !alternativesHaveNull(node);
}

function alternativesHaveNull(node: Schema): boolean {
  const any = node.anyOf as Schema[] | undefined;
  return Array.isArray(any) && any.some((n) => n.type === 'null');
}

function pick(node: Schema, keys: string[]): Schema {
  return Object.fromEntries(
    keys.filter((key) => node[key] !== undefined).map((key) => [key, node[key]]),
  );
}
