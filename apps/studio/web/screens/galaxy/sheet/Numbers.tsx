// The parameters of a galaxy as rows of its sheet, in its model and in the
// list of its parameters. One value: typed in its box, or set by the slider
// at its side (see ParamRow); several (e.g. one per ring): see ValuesRow.
// Any box takes an expression too, which the parameter then follows: the
// box shows it, its value now beside it, and a number typed in it frees the
// parameter. One set otherwise in its params block (e.g. by element) says
// so. Whether a fit frees it, and its limits then, are set in the fit;
// those that its params block gives are kept as its value changes.
import type { ReactNode } from 'react';
import type { Options } from '@/entities/library/schema';
import {
  settingOf,
  shortName,
  tiedValues,
  withValues,
  type Param,
  type Setting,
} from '@/entities/parameter/params';
import { ExpressionBox, ParamRow } from '@/features/parameters/ParamRow';
import { readable } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { settled } from '@/shared/lib/values';
import { Row } from '@/shared/ui/field/fields';
import type { GalaxyDraft } from '../useGalaxyDraft';
import { ValuesRow } from './ValuesRow';

export interface NumbersContext {
  draft: GalaxyDraft;
  options: Options;
  params: Param[];
  // The half-width of the field of the view (arcsec), for the reach of the
  // sliders of lengths and positions
  field: number;
}

// Values in a few characters: one, or the first and the last of several
// (e.g. along the rings), or a dash
function valuesText(values: number[]): string {
  if (values.length === 0) return '—';
  const [first, last] = [values[0], values[values.length - 1]];
  return values.every((v) => v === first)
    ? readable(first, 4)
    : `${readable(first, 3)} … ${readable(last, 3)}`;
}

// The text of the value of a setting: its values, a tie, or what the
// screen does not edit
export function valueText(setting: Setting): string {
  if (setting.kind === 'tied') return `= ${setting.expression}`;
  return 'values' in setting ? valuesText(setting.values) : 'set in its params';
}

// A text of values with their unit (one of a sign, e.g. °, right after)
function withUnit(text: string, param: Param): string {
  const unit = unitText(param.unit);
  return `${text}${unit.length > 1 ? ' ' : ''}${unit}`;
}

// What sets the property of a parameter (undefined: none, its default);
// the edits of one gesture (e.g. the drag of a slider) one step of history
function propertySetter(draft: GalaxyDraft, param: Param) {
  return (next: unknown, gesture?: string) =>
    draft.edit(
      (s) => {
        const { [param.name]: _, ...rest } = s.properties;
        return { ...s, properties: next === undefined ? rest : { ...rest, [param.name]: next } };
      },
      { gesture },
    );
}

// A parameter as a row (see the module): its title (else its short name),
// and a note under it, if given; limit: the most its lengths reach (e.g.
// the height of a trait)
export function ParamLine({
  ctx,
  param,
  rings,
  limit,
  open,
  onOpen,
  current,
  note,
}: {
  ctx: NumbersContext;
  param: Param;
  rings: number[] | null;
  limit?: number;
  // (of one of several values)
  open: boolean;
  onOpen: () => void;
  current?: boolean;
  note?: ReactNode;
}) {
  const { draft, options, params } = ctx;
  const properties = draft.state?.properties ?? {};
  const setting = settingOf(properties, param);
  const property = properties[param.name];
  const set = propertySetter(draft, param);
  const field = limit === undefined ? ctx.field : Math.min(ctx.field, limit);
  const title = param.title ?? shortName(param, options, params);
  if ('values' in setting) {
    const setValues = (values: number[], gesture: string) =>
      set(withValues(property, param, values), gesture);
    const row = {
      param,
      title,
      note,
      field,
      current,
      onText: (expression: string) => set(expression),
    };
    return param.size === 1 ? (
      <ParamRow
        {...row}
        value={setting.values[0] ?? param.default ?? 0}
        onValue={(v) => setValues([v], param.name)}
      />
    ) : (
      <ValuesRow
        {...row}
        values={setting.values}
        rings={rings}
        open={open}
        onOpen={onOpen}
        onValues={setValues}
      />
    );
  }
  const row = {
    title,
    titleProps: { title: [param.desc, param.name].filter(Boolean).join('\n') },
    unit: unitText(param.unit),
    sub: note,
    current,
  };
  if (setting.kind === 'tied') {
    const now = tiedValues(setting.expression, properties, params);
    const untie = (value: number) => {
      const v = settled(value, param);
      if (v !== null) set(v);
    };
    return (
      <Row
        {...row}
        box={
          <ExpressionBox
            expression={setting.expression}
            label={title}
            onText={(expression) => set(expression)}
            onNumber={untie}
          />
        }
        beside={
          now.length > 0 && (
            <span className="gm-now" title="Its value now">
              {valuesText(now)}
            </span>
          )
        }
      />
    );
  }
  return (
    <Row
      {...row}
      box={
        <span className="gm-words" title="By element, solved from the data, or by a transform">
          Set in its params
        </span>
      }
    />
  );
}

// The text of a parameter's value (see valueText), for lines that list them
export function paramText(ctx: NumbersContext, param: Param): string {
  const setting = settingOf(ctx.draft.state?.properties ?? {}, param);
  const text = valueText(setting);
  return `${shortName(param, ctx.options, ctx.params)} ${'values' in setting ? withUnit(text, param) : text}`;
}

// The value of a parameter with its unit, if it is known (null: e.g. of one
// that follows an expression, which the fit works out)
export function knownText(ctx: NumbersContext, param: Param): string | null {
  const properties = ctx.draft.state?.properties ?? {};
  const setting = settingOf(properties, param);
  const values =
    'values' in setting
      ? setting.values
      : setting.kind === 'tied'
        ? tiedValues(setting.expression, properties, ctx.params)
        : [];
  return values.length > 0 ? withUnit(valuesText(values), param) : null;
}
