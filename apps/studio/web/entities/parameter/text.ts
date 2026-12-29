// The values of a parameter in a few characters.
import type { Options } from '@/entities/library/schema';
import { readable } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { shortName } from './owners';
import type { Param, Properties } from './param';
import { settingOf, type Setting } from './setting';
import { tiedValues } from './ties';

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

// The piece that a parameter is of
interface Piece {
  options: Options;
  params: Param[];
  properties: Properties;
}

// What a parameter is set to, its values with their unit
export function propertyText(param: Param, properties: Properties): string {
  const setting = settingOf(properties, param);
  const text = settingText(setting);
  return 'values' in setting ? withUnit(text, param) : text;
}

// A parameter and what it is set to, for a line that lists some
export const paramText = (param: Param, { options, params, properties }: Piece): string =>
  `${shortName(param, options, params)} ${propertyText(param, properties)}`;

// The value of a parameter with its unit, if it is known (null: e.g. of one that
// follows an expression, which the fit works out)
export function knownText(param: Param, { params, properties }: Piece): string | null {
  const setting = settingOf(properties, param);
  const values =
    'values' in setting
      ? setting.values
      : setting.kind === 'tied'
        ? tiedValues(setting.expression, properties, params)
        : [];
  return values.length > 0 ? withUnit(valuesText(values), param) : null;
}
