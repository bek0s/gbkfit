// Short texts of the parameters of a new run
import type { Param } from '@/entities/parameter/param';
import type { Setting } from '@/entities/parameter/setting';
import { readable } from '@/shared/lib/format';
import type { Options } from '@/shared/lib/options';

// The text of several values in one box: the first and the last, e.g. along the rings
export function endsText(values: number[]): string {
  if (values.length === 0) return 'none';
  const [first, last] = [values[0], values[values.length - 1]];
  return values.every((value) => value === first)
    ? readable(first, 4)
    : `${readable(first, 3)}…${readable(last, 3)}`;
}

// The text of a box whose value is not set. It is the default of the parameter, which the library
// does not use by itself, or 'none'.
export function unsetText(param: Param, property: unknown, isBad: boolean): string {
  if (isBad) return 'needed';
  return property === undefined && param.default !== null ? String(param.default) : 'none';
}

// The text of a setting that takes the place of the boxes
export function fitSettingText(setting: Setting): string {
  if (setting.kind === 'tied') return setting.expression;
  if (setting.kind === 'solved') return 'solved from the data';
  return 'values' in setting ? endsText(setting.values) : 'set in the file';
}

// A prior as text: the title of its type and its options, e.g. 'Gaussian, mean 1'
export function priorText(title: string, options: Options): string {
  return [title, ...Object.entries(options).map(([key, value]) => `${key} ${value}`)].join(', ');
}
