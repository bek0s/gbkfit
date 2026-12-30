// An option as its row shows it: the facts from the schema of the library, and the texts from the
// place where the row is.
import type { ComponentType, ReactNode } from 'react';
import { optionAbout, optionTitle, type Schema } from '@/entities/library/schema';
import type { Options, Path } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { isRequired, type Reading, type ReadingKind } from './reading';

export interface Option {
  // name: The key in the configuration, or the number of an item in a list.
  // title, about: The title and the description.
  name: string;
  title: string;
  about?: string;
  unit?: string;
  path: Path;
  // The name of the option in the list of problems
  problemLabel: string;
  // Shown under the title, e.g. a result of the value
  note?: ReactNode;
  isRequired: boolean;
  // fallback: The value that the library uses if the option is not given.
  // unset: What the library does then, if 'none' would not say it.
  fallback: unknown;
  unset?: string;
  // What provides the option while it is not given, e.g. 'From the data'
  source?: string;
}

// The props of a control that sets an option, for one kind of reading
export interface InputProps<K extends ReadingKind> {
  option: Option;
  reading: Extract<Reading, { kind: K }>;
  value: unknown;
  // Undefined removes the option, which then has its default.
  onChange: (value: unknown) => void;
}

// The props of the rows of the options of an object. Without `keys`, all options of its schema have
// a row.
export interface RowsProps {
  node: Schema;
  keys?: string[];
  value: Options;
  onChange: (value: Options) => void;
  path: Path;
}

// The component that draws the rows of options inside this option. It is passed as a prop, because
// the two files would else import each other.
export interface HasRows {
  Rows: ComponentType<RowsProps>;
}

// The text of an option that the data of a fit provide
export const FROM_DATA = 'From the data';

// The kinds of options with room for this text in their control. For the other kinds, the text is
// under the title.
const SAID_IN_BOX: ReadingKind[] = ['choice', 'switch', 'number', 'axes', 'numbers', 'quantity'];

export function optionOf({
  name,
  node,
  value,
  path,
  reading,
  title = optionTitle(node, name),
  note,
  problemLabel = title,
  fromData = [],
}: {
  name: string;
  node: Schema;
  value: unknown;
  path: Path;
  reading: Reading;
  title?: string;
  note?: ReactNode;
  problemLabel?: string;
  // The options that the data of a fit provide
  fromData?: string[];
}): Option {
  const forms = (node.anyOf ?? []) as Schema[];
  const own = (key: string) => node[key] ?? forms.find((form) => form[key] !== undefined)?.[key];
  const isGiven = value !== undefined && value !== null;
  const unit = own('unit');
  const unset = typeof node.unset === 'string' ? node.unset : undefined;
  const source = !isGiven && fromData.includes(String(path[0])) ? FROM_DATA : undefined;
  // The line stays, but empty, once the option is given. So the height of the row does not change.
  const without = unset === undefined ? undefined : isGiven ? '\u00a0' : unset;
  return {
    name,
    title,
    about: optionAbout(node, name),
    unit: typeof unit === 'string' ? unitText(unit) : undefined,
    path,
    problemLabel,
    note: source ? (SAID_IN_BOX.includes(reading.kind) ? undefined : source) : (note ?? without),
    isRequired: isRequired(node),
    fallback: own('default'),
    unset,
    source,
  };
}
