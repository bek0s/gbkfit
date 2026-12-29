// A form of options made from the JSON Schema of the configurations of
// GBKFIT (see the server's /library, written from the signatures of the
// library), in the rows of the sheets (see Row): a row for
// each option, of its title, unit, type, range and default, its
// description in its tooltip. A family (e.g. a PSF: one of its members,
// chosen by its option type) is a choice of the member and the rows of
// its options; a list of a family (e.g. the PSFs of a sum), a group of
// such rows for each. A file is one of the project (imported or
// uploaded), and its array, if it has several. What the form cannot
// edit (e.g. a table along the spectral axis) is shown as it is, and
// kept.
import { createContext, useContext, useState, type ReactNode } from 'react';
import { arrayRef } from '@/entities/dataset/arrays';
import { useLibrary } from '@/entities/library/queries';
import {
  choicesOf,
  formLabel,
  isObject,
  memberOf,
  membersOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  requiredOf,
  resolve,
  retypedAs,
  startOfMember,
  typeOf,
  typesAmong,
  withinBounds,
  withKey,
  type Defs,
  type Options,
  type Path,
  type Schema,
} from '@/entities/library/schema';
import {
  ArrayButton,
  FileLine,
  SourceButton,
  sourceEntries,
} from '@/features/data-files/FileEditor';
import { joinPath } from '@/features/data-files/FilePicker';
import { useFileSource } from '@/features/data-files/FileSources';
import { useDescription } from '@/shared/api/queries';
import { niceBelow } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { rangeText } from '@/shared/lib/values';
import { Button } from '@/shared/ui/button/Button';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { ListInput } from '@/shared/ui/field/ListInput';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { Slider } from '@/shared/ui/field/Slider';
import { TextInput } from '@/shared/ui/field/TextInput';
import { UnitMenu } from '@/shared/ui/field/UnitMenu';
import { useQuantity } from '@/shared/ui/field/useQuantity';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Row, Rows } from '@/shared/ui/sheet/Row';
import { Failure, Note } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';

// What the rows share: the definitions of the schema, the project (the
// files are its own, relative to it), and the type a new member of a
// family starts as, by family (e.g. a Gaussian PSF added to a sum; its
// options are the library's start of it, see newMember)
interface FormContext {
  defs: Defs;
  project: string;
  firstTypes: Record<string, string>;
  // The blocks of the project by folder (their names), and how one opens
  blocks: Record<string, string[]>;
  // The folders of the blocks of families (e.g. 'psfs' of 'psf'): an
  // option of one of them can be a block of the project instead, by its
  // name (see useBlockFolders)
  blockFolders: Record<string, string>;
  openBlock?: (folder: string, name: string) => void;
  // Whether numbers have sliders too (see sliderOf)
  sliders: boolean;
  // The title of the choice of a type (e.g. 'Shape', of a PSF)
  typeTitle: string;
}

const Context = createContext<FormContext | null>(null);

function useForm(): FormContext {
  const form = useContext(Context);
  if (form === null) throw new Error('a row of a schema is used out of a form');
  return form;
}

// The folders of the blocks of families (see FormContext)
function useBlockFolders(): Record<string, string> {
  const folders = useLibrary().data?.piece_folders ?? [];
  return Object.fromEntries(
    folders.flatMap((folder) => (folder.family ? [[folder.family, folder.name]] : [])),
  );
}

type FormProps = { defs: Defs; project: string } & Partial<
  Omit<FormContext, 'defs' | 'project' | 'blockFolders'>
>;

function FormProvider({
  defs,
  project,
  firstTypes = {},
  blocks = {},
  openBlock,
  sliders = false,
  typeTitle = 'Type',
  children,
}: FormProps & { children: ReactNode }) {
  const blockFolders = useBlockFolders();
  return (
    <Context.Provider
      value={{ defs, project, firstTypes, blocks, blockFolders, openBlock, sliders, typeTitle }}
    >
      {children}
    </Context.Provider>
  );
}

// The rows of a definition of the schema (e.g. 'psf'), or of a node of it
// (e.g. the density of a disk), of its options; each the home of the
// problems of its path, if that of the options is given (see Problems)
export function SchemaForm({
  def,
  node: given,
  value,
  onChange,
  path,
  ...form
}: FormProps & {
  def?: string;
  node?: Schema;
  value: Options;
  onChange: (value: Options) => void;
  path?: Path;
}) {
  const node = given ?? (def === undefined ? undefined : form.defs[def]);
  if (node === undefined) return <Failure>The schema has no {def}.</Failure>;
  return (
    <FormProvider {...form}>
      <Rows>
        <FormRows node={node} family={def} value={value} path={path} onChange={onChange} />
      </Rows>
    </FormProvider>
  );
}

function FormRows({
  node,
  family,
  value,
  path,
  onChange,
}: {
  node: Schema;
  family?: string;
  value: Options;
  path?: Path;
  onChange: (value: Options) => void;
}) {
  const form = useForm();
  const reading = readingOf(node, value, form, family);
  if (reading.kind === 'member')
    return (
      <MemberRows
        reading={reading}
        title={form.typeTitle}
        value={value}
        path={path}
        onChange={(next) => onChange(next as Options)}
      />
    );
  return <ObjectRows node={reading.node} value={value} path={path} onChange={onChange} />;
}

// One option of any form as a row of its title, and the rows it holds, if
// it is one of options of its own
export function SchemaOption({
  name,
  node,
  title,
  sub,
  value,
  onChange,
  path,
  ...form
}: FormProps & {
  name: string;
  node: Schema;
  title?: string;
  sub?: ReactNode;
  value: unknown;
  onChange: (value: unknown) => void;
  path?: Path;
}) {
  return (
    <FormProvider {...form}>
      <OptionField
        name={name}
        node={node}
        title={title}
        sub={sub}
        value={value}
        path={path}
        onChange={onChange}
      />
    </FormProvider>
  );
}

// The home of the problems of a path, if it is known
function Home({
  path,
  label,
  children,
}: {
  path: Path | undefined;
  label: string;
  children: ReactNode;
}) {
  return path === undefined ? (
    children
  ) : (
    <ProblemField path={path} label={label}>
      {children}
    </ProblemField>
  );
}

// A new member of a family (e.g. one added to a list): of the type it
// starts as (see FormContext), with the library's start of it
function newMember(defs: Defs, family: string, type: string | undefined): Options {
  if (type === undefined) return {};
  return { type, ...startOfMember(memberOf(defs, family, type)) };
}

// The name of the definition a node refers to (e.g. of a family), if any
function definitionOf(node: Schema): string | undefined {
  const ref = node.$ref;
  return typeof ref === 'string' && ref.startsWith('#/$defs/') ? ref.slice(8) : undefined;
}

// ---------------------------------------------------------------------
// What a value of a node is

type Kind =
  | 'block'
  | 'member'
  | 'object'
  | 'list'
  | 'file'
  | 'quantity'
  | 'number'
  | 'numbers'
  | 'switch'
  | 'choice'
  | 'text'
  | 'kept';

// How a value of a node of the schema is read: what it is, the node of it
// (that of the alternative it is of), and of a member of a family, the
// name of the family, and whether it can be none
interface Reading {
  kind: Kind;
  node: Schema;
  family: string;
  nullable: boolean;
}

type Families = Pick<FormContext, 'defs' | 'blockFolders'>;

// The value of a node (undefined: none), as it is read: of a choice of
// schemas (anyOf), by the value: e.g. a number or a table along the
// spectral axis; a filename or a filename and its HDU; a value or none
// (null: its default)
function readingOf(
  node: Schema,
  value: unknown,
  form: Families,
  family?: string,
  nullable = false,
): Reading {
  const { defs, blockFolders } = form;
  const resolved = resolve(node, defs);
  const name = family ?? definitionOf(node) ?? '';
  const as = (kind: Kind, of: Schema = resolved): Reading => ({
    kind,
    node: of,
    family: name,
    nullable,
  });
  if (typeof value === 'string' && blockFolders[name]) return as('block');
  if (resolved.oneOf && membersOf(resolved, defs).length > 0) return as('member');
  const branches = resolved.anyOf as Schema[] | undefined;
  if (!branches) return as(plainKindOf(resolved, value, defs));

  const all = branches.map((branch) => ({ branch, node: resolve(branch, defs) }));
  const some = all.filter((each) => each.node.type !== 'null');
  const isNullable = some.length < all.length;
  const find = (test: (node: Schema) => boolean) => some.find((each) => test(each.node));
  const within = (each: { branch: Schema }) =>
    readingOf(each.branch, value, form, undefined, isNullable);
  const isNone = value === undefined || value === null;
  if (all.some((each) => each.node.format === 'path')) return as('file');
  const quantity = find((n) => n.format === 'quantity');
  if (quantity && (value === undefined || typeof value === 'string'))
    return as('quantity', quantity.node);
  if (typeof value === 'string') {
    const block = some
      .map((each) => definitionOf(each.branch))
      .find((each) => each && blockFolders[each]);
    if (block) return { ...as('block'), family: block };
  }
  // (the default of a choice of schemas is on the choice)
  const own = (n: Schema) => ({ ...n, default: resolved.default });
  if (typeof value === 'string' || value === undefined) {
    const choice = find(
      (n) =>
        choicesOf(n) !== null &&
        (value === undefined || choicesOf(n)!.some((c) => c.value === value)),
    );
    if (choice) return as('choice', own(choice.node));
    const text = find((n) => n.type === 'string');
    if (typeof value === 'string' && text) return as('text', text.node);
  }
  const number = find((n) => n.type === 'number' || n.type === 'integer');
  if (number && (isNone || typeof value === 'number')) return as('number', own(number.node));
  const flag = find((n) => n.type === 'boolean');
  if (flag && (value === undefined || typeof value === 'boolean'))
    return as('switch', own(flag.node));
  const numbers = find(
    (n) => n.type === 'array' && resolve((n.items as Schema) ?? {}, defs).type === 'number',
  );
  if (numbers && (isNone || (Array.isArray(value) && value.every((v) => typeof v === 'number'))))
    return as('numbers', numbers.node);
  const list = find((n) => n.type === 'array');
  if (Array.isArray(value) && list) return within(list);
  const options = find((n) => n.type !== 'array' && (n.oneOf !== undefined || n.type === 'object'));
  if ((value === undefined || isObject(value)) && options) return within(options);
  return some.length === 1 ? within(some[0]) : as('kept');
}

// What a value of a node of one type is
function plainKindOf(node: Schema, value: unknown, defs: Defs): Kind {
  if (node.type === 'number' || node.type === 'integer')
    return typeof value === 'number' || value === undefined ? 'number' : 'kept';
  if (node.type === 'boolean') return 'switch';
  if (choicesOf(node)) return 'choice';
  if (node.type === 'string' && node.format === 'path') return 'file';
  if (node.type === 'string' && node.format === 'quantity')
    return typeof value === 'string' || value === undefined ? 'quantity' : 'kept';
  if (node.type === 'string') return 'text';
  if (node.type === 'array') {
    const items = resolve((node.items as Schema) ?? {}, defs);
    if (items.type === 'number' || items.type === 'integer') return 'numbers';
    if (membersOf(items, defs).length > 0) return 'list';
  }
  return node.type === 'object' && node.properties ? 'object' : 'kept';
}

// ---------------------------------------------------------------------
// The rows

// The rows of the options of an object (but its type)
function ObjectRows({
  node,
  value,
  path,
  onChange,
}: {
  node: Schema;
  value: Options;
  path?: Path;
  onChange: (value: Options) => void;
}) {
  const properties = propertiesOf(node);
  const required = requiredOf(node);
  const set = (key: string, next: unknown) => onChange(withKey(value, key, next));
  // (options it has that the schema has not: kept, and shown)
  const unknown = Object.keys(value).filter((key) => key !== 'type' && !(key in properties));
  return (
    <>
      {Object.entries(properties)
        .filter(([key]) => key !== 'type')
        .map(([key, property]) => (
          <Home key={key} path={path && [...path, key]} label={optionTitle(property, key)}>
            <OptionField
              name={key}
              node={property}
              required={required.includes(key)}
              value={value[key]}
              path={path && [...path, key]}
              onChange={(next) => set(key, next)}
            />
          </Home>
        ))}
      {unknown.map((key) => (
        <Row
          key={key}
          label={key}
          about="An option this type does not take: the configuration is invalid with it"
          control={
            <>
              <Failure inline>{JSON.stringify(value[key])}</Failure>
              <RemoveButton label={`Remove ${key}`} onClick={() => set(key, undefined)} />
            </>
          }
        />
      ))}
    </>
  );
}

// An option: its row, and under it, in a group, the rows it holds
function OptionField({
  name,
  node,
  title = optionTitle(node, name),
  sub,
  family,
  required = false,
  beside,
  value,
  path,
  onChange,
}: {
  name: string;
  node: Schema;
  title?: string;
  sub?: ReactNode;
  // The family it is of, if its node does not say it
  family?: string;
  required?: boolean;
  // (at the end of its row, e.g. what removes it from its list)
  beside?: ReactNode;
  value: unknown;
  path?: Path;
  onChange: (value: unknown) => void;
}) {
  const form = useForm();
  const { defs } = form;
  const reading = readingOf(node, value, form, family);
  const about = optionAbout(node, name);
  const slider = form.sliders ? sliderOf(name, node, defs, value) : null;
  const row = (box: ReactNode, more: ReactNode = beside) => (
    <Row
      label={title}
      about={about}
      unit={unitText(typeof node.unit === 'string' ? node.unit : null)}
      note={sub}
      control={
        <>
          {box}
          {more}
        </>
      }
    />
  );
  switch (reading.kind) {
    case 'member':
      return (
        <MemberRows
          reading={reading}
          title={title}
          about={about}
          sub={sub}
          beside={beside}
          nested
          value={value}
          path={path}
          onChange={onChange}
        />
      );
    case 'list':
      return (
        <>
          {row(null)}
          <ListRows
            node={reading.node.items as Schema}
            value={value}
            path={path}
            onChange={onChange}
          />
        </>
      );
    case 'object':
      // (options of their own, not given: added on demand, as their rows
      // are many; given, they can go)
      if (!required && value === undefined) {
        return row(
          <Button kind="small" onClick={() => onChange({})}>
            + Set
          </Button>,
        );
      }
      return (
        <>
          {row(
            null,
            beside ??
              (!required && (
                <RemoveButton
                  label={`Remove ${title.toLowerCase()}`}
                  onClick={() => onChange(undefined)}
                />
              )),
          )}
          <div className="ob-group">
            <ObjectRows
              node={reading.node}
              value={isObject(value) ? value : {}}
              path={path}
              onChange={onChange}
            />
          </div>
        </>
      );
    case 'quantity':
      return (
        <QuantityRow
          title={title}
          about={about}
          sub={sub}
          node={reading.node}
          required={required}
          beside={beside}
          value={value as string | undefined}
          onChange={onChange}
        />
      );
    case 'block':
      return row(<BlockBox family={reading.family} value={value as string} onChange={onChange} />);
    case 'file':
      return row(<FileBox project={form.project} value={value} onChange={onChange} />);
    case 'number':
      return row(
        <NumberBox
          label={title}
          node={reading.node}
          required={required}
          slider={slider}
          value={typeof value === 'number' ? value : undefined}
          onChange={onChange}
        />,
      );
    case 'numbers': {
      const items = resolve((reading.node.items as Schema) ?? {}, defs);
      return row(
        <ListInput
          label={title}
          none={reading.nullable ? 'none' : 'e.g. 1, 1'}
          valid={(v) => withinBounds(v, [items])}
          value={value}
          onChange={onChange}
        />,
      );
    }
    case 'switch':
      return row(
        <SwitchBox
          label={title}
          fallback={reading.node.default}
          value={value}
          onChange={onChange}
        />,
      );
    case 'choice':
      return row(<ValueBox label={title} node={reading.node} value={value} onChange={onChange} />);
    case 'text':
      return row(
        <TextInput
          label={title}
          value={typeof value === 'string' ? value : ''}
          placeholder={reading.node.default != null ? String(reading.node.default) : 'none'}
          onChange={(next) => onChange(next === '' ? undefined : next)}
        />,
      );
    case 'kept':
      return row(<Kept value={value} onChange={onChange} />);
  }
}

// A member of a family: the choice of its type, and the rows of its
// options (in a group, of one that is an option itself); a new type keeps
// the options of the old that it has too
function MemberRows({
  reading: { node, family, nullable },
  title,
  about,
  sub,
  beside,
  nested = false,
  value,
  path,
  onChange,
}: {
  reading: Reading;
  title: string;
  about?: string;
  sub?: ReactNode;
  beside?: ReactNode;
  nested?: boolean;
  value: unknown;
  path?: Path;
  onChange: (value: unknown) => void;
}) {
  const { defs, blocks, blockFolders } = useForm();
  const members = membersOf(node, defs);
  // (a family of blocks of the project can name one instead)
  const named = blockFolders[family] ? (blocks[blockFolders[family]] ?? []) : [];
  const options = isObject(value) ? value : {};
  const type = typeof options.type === 'string' ? options.type : undefined;
  // (a type of several members, e.g. of options or of a file: that whose
  // options it has, the one chosen of those that fit, e.g. before any of
  // its options are given, or the first)
  const [chosen, setChosen] = useState(0);
  const ofType = members.filter((m) => typeOf(m) === type);
  const fit = ofType.filter((m) =>
    Object.keys(options).every((key) => key === 'type' || key in propertiesOf(m)),
  );
  const member = fit.includes(ofType[chosen]) ? ofType[chosen] : (fit[0] ?? ofType[0]);
  const types = typesAmong(members, family);
  // (another member keeps the options it has too, and starts the others as
  // the library does)
  const startAs = (of: Schema[]) =>
    onChange(retypedAs(of, options, { type: typeOf(of[0]), ...startOfMember(of[0]) }));
  const rows = member && (
    <>
      {ofType.length > 1 && (
        <Row
          label="Given by"
          control={
            <ChoiceBox
              label={`What ${title.toLowerCase()} is given by`}
              text={formLabel(member, ofType)}
              entries={ofType.map((m, i) => ({
                label: formLabel(m, ofType),
                current: m === member,
                onClick: () => {
                  setChosen(i);
                  startAs([m]);
                },
              }))}
            />
          }
        />
      )}
      <ObjectRows node={member} value={options} path={path} onChange={onChange} />
    </>
  );
  return (
    <>
      <Row
        label={title}
        about={about}
        note={sub}
        control={
          <>
            <ChoiceBox
              label={title}
              text={
                type === undefined ? (
                  <span data-default>{nullable ? 'None' : 'Choose'}</span>
                ) : (
                  (types.find((t) => t.value === type)?.label ?? type)
                )
              }
              entries={[
                ...(nullable
                  ? [
                      {
                        label: 'None',
                        current: type === undefined,
                        onClick: () => onChange(undefined),
                      },
                    ]
                  : []),
                ...types.map((t) => ({
                  label: t.label,
                  description: t.description,
                  current: t.value === type,
                  onClick: () =>
                    t.value !== type && startAs(members.filter((m) => typeOf(m) === t.value)),
                })),
                ...(named.length > 0
                  ? [
                      { section: 'Shared' },
                      ...named.map((name) => ({ label: name, onClick: () => onChange(name) })),
                    ]
                  : []),
              ]}
            />
            {beside}
          </>
        }
      />
      {nested && rows ? <div className="ob-group">{rows}</div> : rows}
    </>
  );
}

// A list of members of a family (e.g. the PSFs of a sum), in a group: the
// rows of each, which can go, and a button for another
function ListRows({
  node,
  value,
  path,
  onChange,
}: {
  node: Schema;
  value: unknown;
  path?: Path;
  onChange: (value: unknown) => void;
}) {
  const { defs, firstTypes } = useForm();
  const family = definitionOf(node) ?? '';
  // (its name for people, as the library gives it: e.g. 'LSF')
  const title = typeof defs[family]?.title === 'string' ? defs[family].title : family;
  const items = Array.isArray(value) ? value : [];
  return (
    <div className="ob-group">
      {items.map((item, i) => (
        <OptionField
          key={i}
          name={family}
          node={node}
          family={family}
          title={`${title} ${i + 1}`}
          beside={
            <RemoveButton
              label={`Remove ${title} ${i + 1}`}
              onClick={() => onChange(items.filter((_, j) => j !== i))}
            />
          }
          value={item}
          path={path && [...path, i]}
          onChange={(next) => onChange(items.map((old, j) => (j === i ? next : old)))}
        />
      ))}
      <Button
        kind="dashed"
        onClick={() => onChange([...items, newMember(defs, family, firstTypes[family])])}
      >
        + Add {title}
      </Button>
    </div>
  );
}

// ---------------------------------------------------------------------
// What the boxes hold

// A block of the project named in place of options (e.g. the PSF of an
// instrument): its name, which can be another, or options in place
// instead; it opens
function BlockBox({
  family,
  value,
  onChange,
}: {
  family: string;
  value: string;
  onChange: (value: unknown) => void;
}) {
  const { defs, blocks, blockFolders, firstTypes, openBlock } = useForm();
  const folder = blockFolders[family];
  const names = blocks[folder] ?? [];
  const isMissing = !names.includes(value);
  return (
    <>
      <ChoiceBox
        label={`The ${family} of the project`}
        text={isMissing ? `${value} (missing)` : value}
        invalid={isMissing}
        entries={[
          ...names.map((name) => ({
            label: name,
            current: name === value,
            onClick: () => onChange(name),
          })),
          { line: true },
          {
            label: 'Options here instead',
            onClick: () => onChange(newMember(defs, family, firstTypes[family])),
          },
        ]}
      />
      {openBlock && !isMissing && (
        <Button
          kind="small"
          title={`Open the ${family} ${value}`}
          onClick={() => openBlock(folder, value)}
        >
          Open
        </Button>
      )}
    </>
  );
}

// One of a few values: its menu, the default said while none is given
function ValuePick({
  label,
  choices,
  fallback,
  value,
  onChange,
}: {
  label: string;
  choices: { value: unknown; title: string }[];
  fallback: unknown;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const isGiven = value !== undefined && value !== null;
  const byDefault = choices.find((c) => c.value === fallback)?.title;
  const entries: MenuEntry[] = [
    {
      label: byDefault ? `By default (${byDefault})` : 'By default',
      current: !isGiven,
      onClick: () => onChange(undefined),
    },
    ...choices.map((c) => ({
      label: c.title,
      current: isGiven && c.value === value,
      onClick: () => onChange(c.value),
    })),
  ];
  const text = isGiven ? (
    (choices.find((c) => c.value === value)?.title ?? String(value))
  ) : (
    <span data-default>{byDefault ?? 'By default'}</span>
  );
  return <ChoiceBox label={label} text={text} entries={entries} />;
}

function ValueBox({
  label,
  node,
  value,
  onChange,
}: {
  label: string;
  node: Schema;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  return (
    <ValuePick
      label={label}
      choices={choicesOf(node) ?? []}
      fallback={node.default}
      value={value}
      onChange={onChange}
    />
  );
}

const SWITCH = [
  { value: false, title: 'Off' },
  { value: true, title: 'On' },
];

function SwitchBox({
  label,
  fallback,
  value,
  onChange,
}: {
  label: string;
  fallback: unknown;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  return (
    <ValuePick
      label={label}
      choices={SWITCH}
      fallback={fallback}
      value={value}
      onChange={onChange}
    />
  );
}

// A quantity of one value (see Quantity), its text as the library reads it
// (e.g. '2.5 Angstrom'), with a slider of one in velocity
function QuantityRow({
  title,
  about,
  sub,
  node,
  required,
  beside,
  value,
  onChange,
}: {
  title: string;
  about: string;
  sub?: ReactNode;
  node: Schema;
  required: boolean;
  beside?: ReactNode;
  value: string | undefined;
  onChange: (value: unknown) => void;
}) {
  const { sliders } = useForm();
  const kinds = isObject(node.unitKinds) ? (node.unitKinds as Record<string, string[]>) : {};
  const { number, unit, setNumber, setUnit } = useQuantity(value, kinds, onChange, [SPEED]);
  return (
    <Row
      label={title}
      about={about}
      unit={
        <UnitMenu
          label={`The unit of ${title.toLowerCase()}`}
          unit={unit}
          kinds={kinds}
          onChange={setUnit}
        />
      }
      note={sub}
      control={
        <>
          <NumberBox
            label={title}
            node={{ type: 'number' }}
            required={required}
            slider={sliders && unit === SPEED ? SPEEDS : null}
            value={number}
            onChange={setNumber}
          />
          {beside}
        </>
      }
    />
  );
}

// The slider of a number: from min to max by step; or, logarithmic (of a
// width, above 0 without an end), from min to max, each step the same
// fraction of the value
interface SliderSpec {
  min: number;
  max: number;
  step: number;
  log?: boolean;
}

// The slider of an option, by its name, its range and its unit, if it has
// one: a range of its own (e.g. an axis ratio, in (0, 1]), an angle (0 to
// 180 degrees), the slope of a profile (beta), or a width above 0 (arcsec:
// from a fine seeing to a radio beam; see SPEEDS); none for others, or a
// value that is not a number (e.g. a table)
function sliderOf(name: string, property: Schema, defs: Defs, value: unknown): SliderSpec | null {
  if (value !== undefined && typeof value !== 'number') return null;
  const resolved = resolve(property, defs);
  const branches = ((resolved.anyOf as Schema[] | undefined) ?? [resolved]).map((b) =>
    resolve(b, defs),
  );
  const number = branches.find((b) => b.type === 'number');
  if (number === undefined) return null;
  const unit = resolved.unit;
  const low = (number.exclusiveMinimum ?? number.minimum) as number | undefined;
  const high = (number.exclusiveMaximum ?? number.maximum) as number | undefined;
  if (low !== undefined && high !== undefined) {
    const step = niceBelow((high - low) / 100);
    return {
      min: number.exclusiveMinimum !== undefined ? low + step : low,
      max: number.exclusiveMaximum !== undefined ? high - step : high,
      step,
    };
  }
  if (unit === 'deg') return { min: 0, max: 180, step: 1 };
  if (name === 'beta')
    return low === 1 ? { min: 1.05, max: 10, step: 0.05 } : { min: 0.2, max: 8, step: 0.05 };
  if (low !== 0) return null;
  if (unit === 'arcsec') return { min: 0.01, max: 100, step: LOG_STEP, log: true };
  if (unit === SPEED) return SPEEDS;
  return null;
}

// (the step of a logarithmic slider, of the logarithm of the value: about
// 2% of the value; 400 steps over the 4 decades of its range)
const LOG_STEP = 0.01;

// The slider of a width in velocity (e.g. of an LSF), and its unit
const SPEED = 'km/s';
const SPEEDS: SliderSpec = { min: 0.1, max: 1000, step: LOG_STEP, log: true };

// A number (blank: none, its default shown), with a slider beside it, if
// it has one (see sliderOf)
function NumberBox({
  label,
  node,
  required,
  slider,
  value,
  onChange,
}: {
  label: string;
  node: Schema;
  required: boolean;
  slider: SliderSpec | null;
  value: number | undefined;
  onChange: (value: number | undefined) => void;
}) {
  const fallback = typeof node.default === 'number' ? node.default : undefined;
  const allowed = rangeText({
    min: (node.exclusiveMinimum ?? node.minimum ?? null) as number | null,
    max: (node.exclusiveMaximum ?? node.maximum ?? null) as number | null,
    min_exclusive: node.exclusiveMinimum !== undefined,
    max_exclusive: node.exclusiveMaximum !== undefined,
  });
  return (
    <>
      <NumberInput
        value={value}
        label={label}
        placeholder={fallback !== undefined ? String(fallback) : required ? 'required' : 'none'}
        valid={(v) => withinBounds(v, [node])}
        allowed={allowed}
        onChange={onChange}
        onClear={() => onChange(undefined)}
      />
      {slider && (
        <NumberSlider spec={slider} label={label} value={value ?? fallback} onChange={onChange} />
      )}
    </>
  );
}

// The slider of a number. A logarithmic one moves along the logarithm of
// the value, and gives it to 3 significant digits; a value beyond its ends
// puts it at one
function NumberSlider({
  spec,
  label,
  value,
  onChange,
}: {
  spec: SliderSpec;
  label: string;
  value: number | undefined;
  onChange: (value: number) => void;
}) {
  const isLog = spec.log === true;
  const [min, max] = isLog ? [Math.log10(spec.min), Math.log10(spec.max)] : [spec.min, spec.max];
  const at =
    value === undefined || (isLog && !(value > 0)) ? min : isLog ? Math.log10(value) : value;
  const set = (fraction: number) => {
    const x = min + Math.round((fraction * (max - min)) / spec.step) * spec.step;
    onChange(Number((isLog ? 10 ** x : Math.min(max, x)).toPrecision(isLog ? 3 : 6)));
  };
  return (
    <Slider
      label={label}
      at={Math.min(1, Math.max(0, (at - min) / (max - min)))}
      step={spec.step / (max - min)}
      onAt={set}
    />
  );
}

// A file of a project (a path relative to it), or a file and its array
// (its HDU): where it comes from (the workspace, the computer), and of a
// file of several arrays, which
export function FileBox({
  project,
  value,
  onChange,
}: {
  project: string;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const { file, hdu } = (
    typeof value === 'string'
      ? { file: value, hdu: undefined }
      : isObject(value)
        ? value
        : { file: undefined, hdu: undefined }
  ) as {
    file?: unknown;
    hdu?: unknown;
  };
  const path = typeof file === 'string' ? file : null;
  const arrays = useDescription(path === null ? null : joinPath(project, path)).data ?? [];
  const prefix = project === '.' ? '' : `${project}/`;
  const set = (nextFile: string | null, nextHdu: unknown) =>
    onChange(
      nextFile === null
        ? undefined
        : nextHdu === undefined
          ? nextFile
          : { file: nextFile, hdu: nextHdu },
    );
  const source = useFileSource(project, (chosen) =>
    set(chosen.startsWith(prefix) ? chosen.slice(prefix.length) : chosen, undefined),
  );
  const chosen = arrays.find((a) => a.name === hdu || a.index === hdu) ?? arrays[0];
  return (
    <div className="form-file">
      <span className="file-lines">
        <FileLine>
          <SourceButton
            file={path ?? undefined}
            label="Where the file comes from"
            entries={sourceEntries(source)}
          />
        </FileLine>
        {path !== null && arrays.length > 1 && (
          <FileLine>
            <ArrayButton
              arrays={arrays}
              current={chosen}
              label="The array of the file"
              onChoose={(array) => set(path, arrayRef(arrays, array))}
            />
          </FileLine>
        )}
      </span>
      {path !== null && (
        <RemoveButton label="Remove the file" onClick={() => set(null, undefined)} />
      )}
      {source.status}
      {source.hidden}
    </div>
  );
}

// A value the form cannot edit (e.g. a table along the spectral axis):
// shown as it is, and kept; it can go
function Kept({ value, onChange }: { value: unknown; onChange: (value: unknown) => void }) {
  if (value === undefined) return <Note inline>Edit it in the file</Note>;
  return (
    <>
      <code className="schema-kept" title={`Not edited here: ${JSON.stringify(value)}`}>
        {JSON.stringify(value)}
      </code>
      <RemoveButton label="Remove it" onClick={() => onChange(undefined)} />
    </>
  );
}
