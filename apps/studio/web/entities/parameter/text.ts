// The values of a parameter in a few characters.
import { readable } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import type { Param, Setting } from './params';

// One value, or the first and the last of several, e.g. along the rings, or a
// dash
export function valuesText(values: number[]): string {
  if (values.length === 0) return '—';
  const [first, last] = [values[0], values[values.length - 1]];
  return values.every((value) => value === first)
    ? readable(first, 4)
    : `${readable(first, 3)} … ${readable(last, 3)}`;
}

// What a setting sets: its values, a tie, or what the screen does not edit
export function settingText(setting: Setting): string {
  if (setting.kind === 'tied') return `= ${setting.expression}`;
  return 'values' in setting ? valuesText(setting.values) : 'set in its params';
}

// A text of values with their unit, one of a sign, e.g. °, right after
export function withUnit(text: string, param: Pick<Param, 'unit'>): string {
  const unit = unitText(param.unit);
  return `${text}${unit.length > 1 ? ' ' : ''}${unit}`;
}
