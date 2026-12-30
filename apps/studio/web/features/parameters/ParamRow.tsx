// The row of a parameter in the sheet of a galaxy or a lens (see Row): its title, its unit, the box
// of its value, and a slider. The tooltip of the title has the name of the parameter. A parameter
// without a value shows its default, faint. A valid value is rounded as it is set (see settled). An
// invalid value stays as typed and is marked. Whether a parameter is free, and its limits, are set
// in a fit, not here.
import { useState, type ReactNode } from 'react';
import { flushSync } from 'react-dom';
import type { Param } from '@/entities/parameter/param';
import { naturalSpan } from '@/entities/parameter/ranges';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { isValid, rangeText, settled } from '@/shared/lib/values';
import { InputBox } from '@/shared/ui/field/Box';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Row } from '@/shared/ui/sheet/Row';
import { SpanSlider } from './SpanSlider';

// The span of a slider. The span stays while the value moves inside it, because a span that
// followed the value would run away from a drag.
//
// The span is found again if the value leaves it, if `of` changes, e.g. to other limits, or if
// `again` is called, e.g. after a typed value. A drag that changes `of` itself calls `keepFor` with
// the new `of` first, and the span stays.
export function useSpan(
  value: number,
  find: () => [number, number],
  of: string,
): { span: [number, number]; again: () => void; keepFor: (of: string) => void } {
  const [kept, setKept] = useState<{ span: [number, number]; of: string; value: number } | null>(
    null,
  );
  // The span of a value outside the valid range does not contain this value. It is kept too.
  const holds =
    kept !== null &&
    kept.of === of &&
    (value === kept.value || (value >= kept.span[0] && value <= kept.span[1]));
  const span = holds ? kept.span : find();
  if (!holds) setKept({ span, of, value });
  return {
    span,
    again: () => setKept(null),
    keepFor: (next) => setKept({ span, of: next, value }),
  };
}

// The text in the box of a parameter without a value: its default, or 'needed' if it has none
export const defaultText = ({ default: byDefault }: Param): string =>
  byDefault === null ? 'needed' : significant(byDefault, 6);

export function ParamRow({
  param,
  value,
  field,
  title,
  note,
  current,
  onValue,
  onText,
}: {
  param: Param;
  // Undefined if the parameter has no value, e.g. a free one with only limits
  value: number | undefined;
  // The half-width of the field of the view (arcsec). The sliders of lengths and positions reach as
  // far.
  field: number;
  // The title of the parameter if this is not given
  title?: ReactNode;
  note?: ReactNode;
  current?: boolean;
  onValue: (value: number) => void;
  // Called with an expression typed in the box, which the parameter then follows
  onText?: (expression: string) => void;
}) {
  const shown = value ?? param.default ?? 0;
  const { span, again } = useSpan(shown, () => naturalSpan(param, shown, field), String(field));
  const set = (v: number) => {
    const s = settled(v, param);
    if (s !== null) onValue(s);
  };
  const name = param.title ?? param.name;
  return (
    <Row
      label={title ?? name}
      about={[param.description, param.name].filter(Boolean).join('\n')}
      unit={unitText(param.unit)}
      note={note}
      current={current}
      control={
        <>
          <NumberInput
            value={value}
            placeholder={value === undefined ? defaultText(param) : undefined}
            label={name}
            valid={(v) => isValid(v, param)}
            allowed={rangeText(param.valid_range)}
            onChange={set}
            onText={onText}
            onDone={again}
          />
          <SpanSlider span={span} value={shown} label={name} onChange={set} />
        </>
      }
    />
  );
}

// The box of a parameter that follows an expression. Another expression, or a number, takes the
// place of the old one as the user leaves the box. An empty box, or Escape, keeps the old
// expression.
export function ExpressionBox({
  expression,
  label,
  placeholder,
  autoFocus,
  bad = false,
  onText,
  onNumber,
  onDone,
}: {
  expression: string;
  label: string;
  placeholder?: string;
  autoFocus?: boolean;
  bad?: boolean;
  onText: (expression: string) => void;
  onNumber: (value: number) => void;
  onDone?: () => void;
}) {
  const [typed, setTyped] = useState<string | null>(null);
  const take = () => {
    const text = typed?.trim() ?? '';
    setTyped(null);
    if (text === '' || text === expression) return;
    if (Number.isNaN(Number(text))) onText(text);
    else onNumber(Number(text));
  };
  return (
    <InputBox
      aria-label={label}
      title={typed === null ? expression : undefined}
      value={typed ?? expression}
      placeholder={placeholder}
      autoFocus={autoFocus}
      invalid={bad}
      spellCheck={false}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => setTyped(event.currentTarget.value)}
      onBlur={() => {
        take();
        onDone?.();
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape') flushSync(() => setTyped(null));
        if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur();
      }}
    />
  );
}
