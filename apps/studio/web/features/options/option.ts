// An option as its row shows it: what the library's schema says of it, and what
// is said of it where it is shown.
import type { ComponentType, ReactNode } from 'react';
import { optionAbout, optionTitle, type Schema } from '@/entities/library/schema';
import type { Options, Path } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { isRequired, type Reading, type ReadingKind } from './reading';

export interface Option {
  // Its key in the configuration (an item of a list: its number), its title, and
  // what it is
  name: string;
  title: string;
  about?: string;
  unit?: string;
  path: Path;
  // What names it among the problems
  problemLabel: string;
  // Under its title, e.g. what its value makes
  note?: ReactNode;
  isRequired: boolean;
  // What it is while it is not given, and what is done then, where 'none' would
  // not say it
  fallback: unknown;
  unset?: string;
  // What gives it while it is not given, e.g. the data of a fit
  source?: string;
}

// What the part of a row that sets a value of a reading takes
export interface InputProps<K extends ReadingKind> {
  option: Option;
  reading: Extract<Reading, { kind: K }>;
  value: unknown;
  // (undefined: not given, its default)
  onChange: (value: unknown) => void;
}

// The rows of the options of an object: of the keys given, or of all of its schema
export interface RowsProps {
  node: Schema;
  keys?: string[];
  value: Options;
  onChange: (value: Options) => void;
  path: Path;
}

// What draws them, given to the part of an option that holds others
export interface HasRows {
  Rows: ComponentType<RowsProps>;
}

// What an option that the data of a fit give reads as
export const FROM_DATA = 'From the data';

// The kinds whose box says that the data give it, as wide as its column; of the
// others, the line under the title does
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
  // The options of the piece that the data give
  fromData?: string[];
}): Option {
  const forms = (node.anyOf ?? []) as Schema[];
  const own = (key: string) => node[key] ?? forms.find((form) => form[key] !== undefined)?.[key];
  const isGiven = value !== undefined && value !== null;
  const unit = own('unit');
  const unset = typeof node.unset === 'string' ? node.unset : undefined;
  const source = !isGiven && fromData.includes(String(path[0])) ? FROM_DATA : undefined;
  // The line of what is done without it keeps its room, so that the row keeps its
  // height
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
