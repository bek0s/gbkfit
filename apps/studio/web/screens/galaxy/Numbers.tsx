// The parameters of a galaxy as rows of its sheet (see ParamRow), in its
// model and in the list of its parameters: of one value, it typed in its
// box, or set by the slider at its side. One of several values (e.g. one
// per ring): the first and the last of them in its box; one tied to an
// expression: its tie, and its value if it is that of another; one set
// otherwise in its params block (e.g. by element): it says so. A click on
// one of these opens it to set (see ParamField): its values (a profile),
// or its tie. Whether a fit frees it, and its limits then, are set in the
// fit; those that its params block gives are kept as its value changes.
import { Popover } from '@mantine/core';
import type { ReactNode } from 'react';
import { significant } from '../../components/format';
import { ParamRow, TitleOf } from '../../components/ParamRow';
import { Row } from '../../components/ui/rows';
import type { GalaxyDraft } from './draft';
import type { Options } from '../../components/schema';
import { settingOf, shortName, valueAt, withValues, type Param, type Properties, type Setting } from '../../components/params';
import { ParamField } from './ParamField';
import { unitText } from '../../components/units';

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
  return values.every((v) => v === first) ? significant(first, 4) : `${significant(first, 3)} … ${significant(last, 3)}`;
}

// The text of the value of a setting: its values, a tie, or what the
// screen does not edit
export function valueText(setting: Setting): string {
  if (setting.kind === 'tied') return `= ${setting.expression}`;
  if (setting.kind === 'other') return 'set in its params';
  return valuesText(setting.values);
}

// The values of a parameter tied to another, or to an element of it (e.g.
// 'gas_vsys', 'gas_posa[0]'): those of the other; none of an expression
// (they are the fit's), or of a tie to a tie
function tiedValues(expression: string, properties: Properties, params: Param[]): number[] {
  const match = /^\s*([A-Za-z_]\w*)\s*(?:\[\s*(\d+)\s*\])?\s*$/.exec(expression);
  const other = match && params.find((p) => p.name === match[1]);
  const setting = other ? settingOf(properties, other) : null;
  if (!match || !setting || (setting.kind !== 'fixed' && setting.kind !== 'free')) return [];
  if (match[2] === undefined) return setting.values;
  const value = valueAt(setting.values, Number(match[2]));
  return value === undefined ? [] : [value];
}

// What sets the property of a parameter (undefined: none, its default);
// the edits of one gesture (e.g. the drag of a slider) one step of history
function propertySetter(draft: GalaxyDraft, param: Param) {
  return (next: unknown, gesture?: string) =>
    draft.edit((s) => {
      const { [param.name]: _, ...rest } = s.properties;
      return { ...s, properties: next === undefined ? rest : { ...rest, [param.name]: next } };
    }, { gesture });
}

// A parameter as a row (see the module): its title (else its short name),
// and under it its name, or a note given; limit: the most its lengths
// reach (e.g. the height of a trait)
export function ParamLine({
  ctx,
  param,
  rings,
  limit,
  open,
  onOpen,
  current,
  title,
  note,
  box,
}: {
  ctx: NumbersContext;
  param: Param;
  rings: number[] | null;
  limit?: number;
  // (of one of several values, or tied)
  open: boolean;
  onOpen: () => void;
  current?: boolean;
  // (e.g. a menu, of the distance)
  title?: ReactNode;
  note?: ReactNode;
  // (in place of its box: e.g. its tie, as it is typed)
  box?: ReactNode;
}) {
  const { draft, options, params } = ctx;
  const properties = draft.state?.properties ?? {};
  const setting = settingOf(properties, param);
  const property = properties[param.name];
  const set = propertySetter(draft, param);
  const field = limit === undefined ? ctx.field : Math.min(ctx.field, limit);
  const heading = title ?? param.title ?? shortName(param, options, params);
  if (param.size === 1 && (setting.kind === 'fixed' || setting.kind === 'free')) {
    return (
      <ParamRow
        param={param}
        title={heading}
        value={setting.values[0] ?? param.default ?? 0}
        field={field}
        onValue={(v) => set(withValues(property, param, [v]), param.name)}
        note={note}
        current={current}
        box={box}
      />
    );
  }
  const several = param.size > 1 ? `${param.name} · ${rings?.length === param.size ? 'per ring' : `${param.size} values`}` : param.name;
  const values = setting.kind === 'tied' ? tiedValues(setting.expression, properties, params) : [];
  return (
    <Popover opened={open} onChange={(next) => next !== open && onOpen()} position="bottom-end" offset={4} width={320} shadow="md" withinPortal trapFocus={false} classNames={{ dropdown: 'gm-pop' }}>
      <Popover.Target>
        <Row
          title={<TitleOf title={heading} unit={setting.kind === 'other' ? null : param.unit} />}
          titleProps={{ title: param.desc ?? undefined }}
          sub={note ?? several}
          open={open}
          onOpen={onOpen}
          // (Escape closes what sets it, the focus on its box)
          onKeyDown={(event) => event.key === 'Escape' && open && onOpen()}
          current={current}
          wide
          box={
            box ?? (
              <button type="button" className="sh-num gm-box" data-kind={setting.kind === 'fixed' || setting.kind === 'free' ? 'many' : setting.kind} title={valueText(setting)} onClick={onOpen}>
                <span>{valueText(setting)}</span>
                {values.length > 0 && <em>{valuesText(values)}</em>}
              </button>
            )
          }
        />
      </Popover.Target>
      <Popover.Dropdown>
        <ParamField
          param={param}
          label={shortName(param, options, params)}
          setting={setting}
          field={field}
          rings={rings}
          onValues={(next, gesture) => set(withValues(property, param, next), gesture)}
          onUntie={() => set(undefined)}
        />
      </Popover.Dropdown>
    </Popover>
  );
}

// The text of a parameter's value (see valueText), for lines that list them
// (a unit of a sign, e.g. °, right after the value)
export function paramText(ctx: NumbersContext, param: Param): string {
  const setting = settingOf(ctx.draft.state?.properties ?? {}, param);
  const unit = setting.kind === 'tied' || setting.kind === 'other' ? '' : unitText(param.unit);
  return `${shortName(param, ctx.options, ctx.params)} ${valueText(setting)}${unit.length > 1 ? ' ' : ''}${unit}`;
}
