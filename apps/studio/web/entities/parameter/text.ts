// The values of a parameter as a short text.
import { readable } from '@/shared/lib/format';
import type { Options } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { shortName } from './owners';
import type { Param, Properties } from './param';
import { settingOf, type Setting } from './setting';
import { tiedValues } from './ties';

// One value if all are equal, the first and the last of several, e.g. along the rings, or a dash if
// there are none
export function valuesText(values: number[]): string {
  if (values.length === 0) return '—';
  const [first, last] = [values[0], values[values.length - 1]];
  return values.every((value) => value === first)
    ? readable(first, 4)
    : `${readable(first, 3)} … ${readable(last, 3)}`;
}

// The text of a setting: its values, the expression of a tie, or a note if the screen cannot edit
// it
export function settingText(setting: Setting): string {
  if (setting.kind === 'tied') return `= ${setting.expression}`;
  return 'values' in setting ? valuesText(setting.values) : 'set in its params';
}

// A text of values with the unit. A unit of a single character, e.g. °, has no space before it.
export function withUnit(text: string, param: Pick<Param, 'unit'>): string {
  const unit = unitText(param.unit);
  return `${text}${unit.length > 1 ? ' ' : ''}${unit}`;
}

// The piece that owns a parameter
interface Piece {
  options: Options;
  params: Param[];
  properties: Properties;
}

// The setting of a parameter as a text, with the unit after values
export function propertyText(param: Param, properties: Properties): string {
  const setting = settingOf(properties, param);
  const text = settingText(setting);
  return 'values' in setting ? withUnit(text, param) : text;
}

// The name and the setting of a parameter, for a line that lists several
export const paramText = (param: Param, { options, params, properties }: Piece): string =>
  `${shortName(param, options, params)} ${propertyText(param, properties)}`;

// The value of a parameter with its unit; null if the value is not known, e.g. if it follows an
// expression that only the fit can compute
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
