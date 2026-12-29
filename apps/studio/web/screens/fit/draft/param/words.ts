// The parameters of a new run in a few words.
import type { Options } from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/param';
import type { Setting } from '@/entities/parameter/setting';
import { readable } from '@/shared/lib/format';

// Several values in a box: the first and the last, e.g. along the rings
export function endsText(values: number[]): string {
  if (values.length === 0) return 'none';
  const [first, last] = [values[0], values[values.length - 1]];
  return values.every((value) => value === first)
    ? readable(first, 4)
    : `${readable(first, 3)}…${readable(last, 3)}`;
}

// A box of a value that is not set: the default of the parameter, which the library
// does not take by itself, or none
export function unsetText(param: Param, property: unknown, isBad: boolean): string {
  if (isBad) return 'needed';
  return property === undefined && param.default !== null ? String(param.default) : 'none';
}

// What a setting gives a parameter
export function settingText(setting: Setting): string {
  if (setting.kind === 'tied') return setting.expression;
  if (setting.kind === 'solved') return 'solved from the data';
  return 'values' in setting ? endsText(setting.values) : 'set in the file';
}

// A prior: the title of its type and its options, e.g. 'Gaussian, mean 1'
export function priorText(title: string, options: Options): string {
  return [title, ...Object.entries(options).map(([key, value]) => `${key} ${value}`)].join(', ');
}
