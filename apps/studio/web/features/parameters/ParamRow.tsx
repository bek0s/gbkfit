// A parameter of a galaxy or a lens as a row of its sheet (see
// Row): its title and unit (its name in its tooltip), a
// note under them, its value in its box, or its default, faint, while it
// has none, and a slider over its span (see naturalSpan). A value is
// settled as it is set (see settled); one that it cannot take stays as
// typed, marked. How a fit takes it (free or fixed, its limits) is set in
// the fit, not here.
import { useState, type ReactNode } from 'react';
import { flushSync } from 'react-dom';
import type { Param } from '@/entities/parameter/param';
import { naturalSpan } from '@/entities/parameter/ranges';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { isValid, rangeText, settled, snap } from '@/shared/lib/values';
import { InputBox } from '@/shared/ui/field/Box';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Slider } from '@/shared/ui/field/Slider';
import { Row } from '@/shared/ui/sheet/Row';

// The span of a slider, kept as its value moves in it (one that followed
// the value would run away from a drag): found again as the value leaves
// it, as what it is of changes (of, e.g. the limits typed), or as asked
// (again, e.g. a value typed); kept for something else, if asked (keepFor,
// e.g. the limits as they are dragged)
export function useSpan(
  value: number,
  find: () => [number, number],
  of: string,
): { span: [number, number]; again: () => void; keepFor: (of: string) => void } {
  const [kept, setKept] = useState<{ span: [number, number]; of: string; value: number } | null>(
    null,
  );
  // (one found for a value that the parameter cannot take does not hold it)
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

// The place of a value on a span, a fraction of it
export function placeIn(span: [number, number], value: number): number {
  return Math.max(0, Math.min(1, (value - span[0]) / (span[1] - span[0] || 1)));
}

// The value at a fraction of a span, rounded as a drag (see snap)
export function valueIn(span: [number, number], at: number): number {
  return snap(span[0] + at * (span[1] - span[0]), span);
}

// What the box of a parameter without a value says: its default, or that it needs one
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
  // Undefined: none, e.g. of a free one that is given its limits alone
  value: number | undefined;
  // The half-width of the field of the view (arcsec), for the reach of the
  // sliders of lengths and positions
  field: number;
  // (else its own)
  title?: ReactNode;
  note?: ReactNode;
  current?: boolean;
  onValue: (value: number) => void;
  // (an expression typed in its box, which it then follows)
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
          <Slider at={placeIn(span, shown)} label={name} onAt={(at) => set(valueIn(span, at))} />
        </>
      }
    />
  );
}

// The expression that a parameter follows, in the place of its value: as
// it is left (onDone), another, or a number, which it then has instead;
// emptied, or by Escape, as it was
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
